"""可微安全层（方案 8.4 节），思路来自 [SEA cbf_lse_layer.py:ExactLSECBFLayer]。

把各方向到障碍的距离合成一个"安全余量" h，要求 h 减小的速度不超过 α·h；不满足时沿
远离障碍的方向修正 vx、vy。它假设指令立即生效，因此只是辅助，不保证绝对不撞。

与 SEA-Nav 的不同（README 也有说明）：
1. 分母用 1e-3，不用 SEA-Nav 的 +1。‖Lg_h‖ 约为 1，+1 会把修正量减半，拦不住撞墙：
   以 1 m/s 正对墙、α = 1、h = 0（离墙 0.43 m）时，+1 仍留下 0.54 m/s，改后为 0。
2. 修正量上限 1.5 m/s，等于把最大前进 1.0 改成最大后退 0.5 所需的量。窄通道中间两侧的
   λ·n 相互抵消，‖Lg_h‖ 接近 0，不设上限修正量会突然变大。
3. 射线方向由外部传入，与实际射线一致。SEA-Nav 的射线覆盖 ±120°，安全层却默认按 ±90°
   生成方向，两者看起来不匹配。
"""

import torch
from torch import nn


class SafetyLayer(nn.Module):
  # 射线条数、kappa、d_safe 三者共同决定干预距离，不能单独改动（方案 8.4 节）。
  d_safe = 0.20  # m [SEA] 0.15 + 0.05
  kappa = 10.0  # [SEA]
  damping = 1e-3  # [自定]
  max_correction = 1.5  # m/s [自定]

  def __init__(self, angles: torch.Tensor) -> None:
    super().__init__()
    directions = torch.stack([angles.cos(), angles.sin()], dim=-1)
    self.register_buffer("directions", directions, persistent=False)

  def forward(
    self, u: torch.Tensor, rays: torch.Tensor, alpha: torch.Tensor
  ) -> torch.Tensor:
    """u: [B, 3] 原始指令；rays: [B, R] 距离，m；alpha: [B, 1]，大于 0。"""
    margin = rays - self.d_safe
    h = -torch.logsumexp(-self.kappa * margin, dim=-1, keepdim=True) / self.kappa
    weight = torch.softmax(-self.kappa * margin, dim=-1)  # 即 exp(−κ(h_i − h))
    lg_h = -weight @ self.directions
    slack = (lg_h * u[:, :2]).sum(dim=-1, keepdim=True) + alpha * h
    eta = -slack / (lg_h.square().sum(dim=-1, keepdim=True) + self.damping)
    correction = eta.clamp(min=0.0) * lg_h
    size = correction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    correction = correction * (self.max_correction / size).clamp(max=1.0)
    return torch.cat([u[:, :2] + correction, u[:, 2:]], dim=-1)
