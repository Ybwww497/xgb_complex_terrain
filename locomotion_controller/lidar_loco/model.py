"""速度估计器 + 策略（方案 6.1 节）。

  6 帧本体数据（270）→ 估计器 → 线速度（3）
  [线速度 3 + 当前本体 45 + 高度 187 + 是否看到过 187] = 422 → 策略 → 12 个动作
"""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization
from tensordict import TensorDict
from torch import nn


class PolicyCore(nn.Module):
  """训练和导出共用的前向计算，保证两者一致。"""

  def __init__(self, est_norm, estimator, obs_norm, mlp) -> None:
    super().__init__()
    self.est_norm, self.estimator = est_norm, estimator
    self.obs_norm, self.mlp = obs_norm, mlp

  def forward(
    self, history: torch.Tensor, heights: torch.Tensor, seen: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    velocity = self.estimator(self.est_norm(history.flatten(1)))
    x = torch.cat([velocity, history[:, -1], heights], dim=-1)
    # "是否看到过"只有 0 和 1，且大多为 1，归一化会把少见的 0 放得很大，故不归一化。
    return self.mlp(torch.cat([self.obs_norm(x), seen], dim=-1)), velocity


class LidarActor(MLPModel):
  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    estimator_hidden_dims: tuple[int, ...] = (128, 64),
    obs_normalization: bool = True,
    **kwargs,
  ) -> None:
    assert obs_normalization, "本模型始终归一化观测"
    # 父类按 obs_dim = 422 建立策略 MLP 和动作分布。
    super().__init__(
      obs, obs_groups, obs_set, output_dim, obs_normalization=False, **kwargs
    )
    _, frames, proprio = obs[self.history_group].shape
    self.points = obs[self.map_group].shape[-1] // 2
    self.obs_normalization = True
    self.obs_normalizer = EmpiricalNormalization(3 + proprio + self.points)
    self.estimator_normalizer = EmpiricalNormalization(frames * proprio)
    # [HIM] 编码器同为 128、64，ELU。
    self.estimator = MLP(frames * proprio, 3, estimator_hidden_dims, "elu")

  def _get_obs_dim(self, obs, obs_groups, obs_set) -> tuple[list[str], int]:
    groups = obs_groups[obs_set]
    self.history_group, self.map_group = groups
    return groups, 3 + obs[self.history_group].shape[-1] + obs[self.map_group].shape[-1]

  def estimate_velocity(self, obs: TensorDict) -> torch.Tensor:
    history = obs[self.history_group].flatten(1)
    return self.estimator(self.estimator_normalizer(history))

  def _raw_input(self, obs: TensorDict) -> torch.Tensor:
    # [HIM] 传给策略前 detach：PPO 的梯度不进入估计器。
    velocity = self.estimate_velocity(obs).detach()
    heights = obs[self.map_group][:, : self.points]
    return torch.cat([velocity, obs[self.history_group][:, -1], heights], dim=-1)

  def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
    seen = obs[self.map_group][:, self.points :]
    return torch.cat([self.obs_normalizer(self._raw_input(obs)), seen], dim=-1)

  def update_normalization(self, obs: TensorDict) -> None:
    with torch.no_grad():
      self.obs_normalizer.update(self._raw_input(obs))
      self.estimator_normalizer.update(obs[self.history_group].flatten(1))

  def export_module(self) -> PolicyCore:
    """导出用。高斯分布的确定性输出就是 MLP 的输出。"""
    parts = (self.estimator_normalizer, self.estimator, self.obs_normalizer, self.mlp)
    return PolicyCore(*(copy.deepcopy(p) for p in parts)).cpu().eval()

  def as_jit(self) -> nn.Module:
    return self.export_module()
