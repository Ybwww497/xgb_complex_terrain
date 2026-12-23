"""PPO + 干预损失（方案 8.4 节）：0.1 × ‖u_safe − u‖²，促使网络自己给出安全指令。"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO


class _InterventionLoss:
  """占用 RSL-RL 的 symmetry 插槽，它正好能在每个小批次加一项损失，不必复制 update()。"""

  use_mirror_loss = True
  mirror_loss_coeff = 0.1  # [SEA ppo.py]

  def augment_batch(self, batch, original_batch_size: int) -> None:
    pass

  def compute_loss(self, actor, batch, original_batch_size: int) -> torch.Tensor:
    # update() 刚用这个小批次对 actor 做过前向计算。
    return actor.intervention.mean()


class NavPPO(PPO):
  def __init__(self, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.symmetry = _InterventionLoss()

  def update(self) -> dict[str, float]:
    losses = super().update()
    losses["intervention"] = losses.pop("symmetry")
    return losses
