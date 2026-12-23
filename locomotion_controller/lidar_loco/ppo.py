"""带速度估计器的 PPO。估计器用监督学习单独优化，PPO 部分沿用 RSL-RL。"""

from __future__ import annotations

from collections.abc import Callable

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

LABEL_GROUP = "privileged_velocity"


class EstimatorPPO(PPO):
  def __init__(self, *args, estimator_learning_rate: float = 1e-3, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    assert not self.is_multi_gpu, "估计器没有实现多卡梯度同步"
    self.estimator_optimizer = torch.optim.Adam(
      self._raw_actor.estimator.parameters(), lr=estimator_learning_rate
    )
    self.velocity_sink: Callable[[torch.Tensor], None] | None = None
    """每步把估计速度交给定位模块，由 runner 设置。"""

  def act(self, obs: TensorDict) -> torch.Tensor:
    if self.velocity_sink is not None:
      self.velocity_sink(self._raw_actor.estimate_velocity(obs))
    return super().act(obs)

  def update(self) -> dict[str, float]:
    # 先更新 PPO 再更新估计器：否则策略输入会变，与采样时记录的动作概率对不上。
    losses = super().update()
    losses["estimator_mse"] = self._update_estimator()
    return losses

  def _update_estimator(self) -> float:
    # super().update() 末尾的 storage.clear() 只把写入位置归零，数据仍在。
    obs = self.storage.observations.flatten(0, 1)
    params = list(self._raw_actor.estimator.parameters())
    size = obs.batch_size[0] // self.num_mini_batches
    total = 0.0
    for _ in range(self.num_learning_epochs):
      order = torch.randperm(obs.batch_size[0], device=self.device)
      for i in range(self.num_mini_batches):
        batch = obs[order[i * size : (i + 1) * size]]
        error = self._raw_actor.estimate_velocity(batch) - batch[LABEL_GROUP]
        loss = error.square().mean()
        self.estimator_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        self.estimator_optimizer.step()
        total += loss.item()
    # 清掉梯度，避免影响下一轮 PPO 对 actor 的梯度裁剪。
    self.estimator_optimizer.zero_grad()
    return total / (self.num_learning_epochs * self.num_mini_batches)

  def save(self) -> dict:
    return {
      **super().save(),
      "estimator_optimizer_state_dict": self.estimator_optimizer.state_dict(),
    }

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    if load_cfg is None or load_cfg.get("optimizer"):
      self.estimator_optimizer.load_state_dict(
        loaded_dict["estimator_optimizer_state_dict"]
      )
    return super().load(loaded_dict, load_cfg, strict)
