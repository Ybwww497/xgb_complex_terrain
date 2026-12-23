"""定位：速度推算（方案 5.2 节）。阶段 5 的 FAST-LIO2 将提供相同的 pos、yaw、rot。

坐标系：每局起点为原点，起始朝向为 x 轴，z 轴竖直向上。
"""

from __future__ import annotations

import torch


def rot_from_gravity_yaw(gravity_b: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """由机身系重力方向（向下的单位向量）和偏航角得到旋转矩阵 [B, 3, 3]。"""
  # Rz(yaw) 左乘"只含横滚、俯仰"的旋转。后者的第三行就是机身系中的"上"。
  up = -torch.nn.functional.normalize(gravity_b, dim=-1)
  # 机身 x 轴在水平面上的投影方向定义为偏航方向。
  cos_pitch = torch.sqrt(up[:, 1] ** 2 + up[:, 2] ** 2).clamp(min=1e-6)
  sin_pitch = -up[:, 0]
  cos_roll, sin_roll = up[:, 2] / cos_pitch, up[:, 1] / cos_pitch
  c, s = torch.cos(yaw), torch.sin(yaw)
  row0 = torch.stack(
    [
      c * cos_pitch,
      c * sin_pitch * sin_roll - s * cos_roll,
      c * sin_pitch * cos_roll + s * sin_roll,
    ],
    dim=-1,
  )
  row1 = torch.stack(
    [
      s * cos_pitch,
      s * sin_pitch * sin_roll + c * cos_roll,
      s * sin_pitch * cos_roll - c * sin_roll,
    ],
    dim=-1,
  )
  return torch.stack([row0, row1, up], dim=1)


def yaw_rate(gravity_b: torch.Tensor, gyro_b: torch.Tensor) -> torch.Tensor:
  """机身角速度换算成偏航角速度（欧拉角公式）。"""
  up = -torch.nn.functional.normalize(gravity_b, dim=-1)
  cos_pitch_sq = (up[:, 1] ** 2 + up[:, 2] ** 2).clamp(min=1e-3)
  return (up[:, 1] * gyro_b[:, 1] + up[:, 2] * gyro_b[:, 2]) / cos_pitch_sq


class DeadReckoning:
  def __init__(self, num_envs: int, device: str) -> None:
    self.pos = torch.zeros(num_envs, 3, device=device)
    self.yaw = torch.zeros(num_envs, device=device)
    self.rot = torch.eye(3, device=device).repeat(num_envs, 1, 1)

  def reset(self, env_ids) -> None:
    self.pos[env_ids] = 0.0
    self.yaw[env_ids] = 0.0

  def update(
    self,
    velocity_b: torch.Tensor,
    gyro_b: torch.Tensor,
    gravity_b: torch.Tensor,
    dt: torch.Tensor,
  ) -> None:
    """velocity_b 是上一步的速度，故先用上一步的姿态推位置，再更新姿态。dt: [B]"""
    step = torch.einsum("bij,bj->bi", self.rot, velocity_b)
    self.pos += step * dt.unsqueeze(-1)
    self.yaw += yaw_rate(gravity_b, gyro_b) * dt
    self.rot.copy_(rot_from_gravity_yaw(gravity_b, self.yaw))
