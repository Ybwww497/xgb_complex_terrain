"""建图：以狗为中心滚动的高度图（方案 5.3 节）。全部在 GPU 上批量计算。

格子按"绝对下标对边长取余"存放。狗移动时不搬数据，只清掉新进入范围的行和列。
"""

from __future__ import annotations

import math

import torch


def rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """把 [M, 2] 的点按每只狗的偏航旋转，得到 [B, M, 2]。"""
  c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
  return torch.stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]], dim=-1)


class HeightMap:
  def __init__(
    self, num_envs: int, device: str, size: float = 12.0, resolution: float = 0.1
  ) -> None:
    # 12 × 12 m [自定]：任意朝向都能裁出完整的 8 × 8 m（对角线 11.3 m）。
    # 0.1 m [现有]：与运控高度图相同。
    self.num_envs, self.res = num_envs, resolution
    self.n = round(size / resolution)
    cells = num_envs * self.n * self.n
    # 末尾多一格，收纳无效点，避免使用形状不固定的布尔索引。
    self._height = torch.zeros(cells + 1, device=device)
    self._seen = torch.zeros(cells + 1, dtype=torch.bool, device=device)
    self._dummy = cells
    self._origin = torch.full((num_envs, 2), -(self.n // 2), device=device)
    self._slots = torch.arange(self.n, device=device)
    self._env_base = (torch.arange(num_envs, device=device) * self.n**2).unsqueeze(-1)

    side = round(8.0 / 0.1)  # [ROAM p15] 导航用 8 × 8 m
    axis = (torch.arange(side, device=device) + 0.5) * 0.1 - 4.0
    gx, gy = torch.meshgrid(axis.flip(0), axis.flip(0), indexing="ij")
    self._nav_side = side
    self._nav_xy = torch.stack([gx.flatten(), gy.flatten()], dim=-1)

  def reset(self, env_ids) -> None:
    self._seen[: self._dummy].view(self.num_envs, -1)[env_ids] = False

  def _flat_index(self, cell: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[B, M, 2] 的绝对格子下标 → 一维存储下标；范围外或无效的指向末尾那格。"""
    rel = cell - self._origin.unsqueeze(1)
    valid = valid & ((rel >= 0) & (rel < self.n)).all(dim=-1)
    slot = cell % self.n
    index = self._env_base + slot[..., 0] * self.n + slot[..., 1]
    return torch.where(valid, index, self._dummy)

  def recenter(self, pos_xy: torch.Tensor) -> None:
    """把范围移到以 pos_xy 为中心，清空新进入范围的格子。"""
    new = torch.floor(pos_xy / self.res).long() - self.n // 2

    def absolute(origin: torch.Tensor) -> torch.Tensor:  # [B, 2] → [B, 2, n]
      origin = origin.unsqueeze(-1)
      return origin + (self._slots - origin) % self.n

    stale = absolute(new) != absolute(self._origin)
    seen = self._seen[: self._dummy].view(self.num_envs, self.n, self.n)
    seen &= ~(stale[:, 0].unsqueeze(2) | stale[:, 1].unsqueeze(1))
    self._origin.copy_(new)

  def insert(self, points: torch.Tensor, valid: torch.Tensor) -> None:
    """写入一帧点云 [B, M, 3]。有命中的格子改为本帧最高点，其余保持旧值。[自定]"""
    cell = torch.floor(points[..., :2] / self.res).long()
    index = self._flat_index(cell, valid).flatten()
    self._height[index] = -math.inf
    self._height.scatter_reduce_(0, index, points[..., 2].flatten(), reduce="amax")
    self._seen[index] = True
    self._seen[self._dummy] = False

  def lookup(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """查询 [B, M, 2] 处的（高度，是否看到过）。没看到的高度没有意义。"""
    cell = torch.floor(xy / self.res).long()
    index = self._flat_index(cell, torch.ones_like(cell[..., 0], dtype=torch.bool))
    return self._height[index], self._seen[index]

  def navigation_map(
    self, pos: torch.Tensor, yaw: torch.Tensor, ground_z: torch.Tensor
  ) -> torch.Tensor:
    """给导航的 [B, 2, 40, 40]：相对脚下地面的高度（截断到 ±1 m）、是否看到过。

    第 0 行在正前方，第 0 列在左侧。0.2 m 一格，取格内最高点。[自定]
    """
    xy = rotate_xy(self._nav_xy, yaw) + pos[:, None, :2]
    height, seen = self.lookup(xy)
    height = (height - ground_z.unsqueeze(-1)).clamp(-1.0, 1.0)
    shape = (self.num_envs, 1, self._nav_side, self._nav_side)
    height = torch.where(seen, height, -2.0).view(shape)
    height = torch.nn.functional.max_pool2d(height, 2)
    seen = height > -1.5
    return torch.cat([torch.where(seen, height, 0.0), seen.float()], dim=1)
