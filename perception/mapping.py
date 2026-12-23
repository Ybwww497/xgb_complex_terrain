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


class LocalGrid:
  """以狗为中心、随偏航旋转的 8 × 8 m 网格，0.1 m 一格，第 0 行在正前方，第 0 列在左侧。

  雷达高度图和仿真真值都用它生成导航地图和射线，保证两者的计算方法相同。
  """

  size = 80  # 8 m [ROAM p15] / 0.1 m [现有]
  num_rays = 60  # 360°，每 6° 一条 [自定]，间隔同 [SEA go2_pos_config.py:ray2d]
  max_range = 3.0  # m [SEA go2_pos_config.py:ray2d]
  step_limit = 0.20  # m，相邻格高差超过它就不可通行 [自定]，依据见方案 8.4 节
  near_range, near_height = 0.6, 0.35  # m [自定]，见 rays
  rear_length, rear_half_width = 0.8, 0.2  # m [自定]，见 rear_seen

  def __init__(self, device: str) -> None:
    axis = 4.0 - (torch.arange(self.size, device=device) + 0.5) * 0.1
    gx, gy = torch.meshgrid(axis, axis, indexing="ij")
    self.xy = torch.stack([gx.flatten(), gy.flatten()], dim=-1)
    """[6400, 2] 各格中心在机身偏航系中的位置。"""
    self.angles = torch.arange(self.num_rays, device=device) * (
      2.0 * math.pi / self.num_rays
    )
    """[60] 射线方向，0 为正前方，逆时针（向左）为正。"""
    self._ranges = torch.arange(1, round(self.max_range / 0.05) + 1, device=device) * 0.05
    x = self.angles.cos().unsqueeze(-1) * self._ranges
    y = self.angles.sin().unsqueeze(-1) * self._ranges
    row, col = (((4.0 - v) / 0.1).floor().long() for v in (x, y))
    self._ray_cells = (row * self.size + col).flatten()
    self._near = self.xy.norm(dim=-1) < self.near_range
    x, y = self.xy[:, 0], self.xy[:, 1]
    rear = (x < 0.0) & (x > -self.rear_length) & (y.abs() < self.rear_half_width)
    self._rear_cells = rear.nonzero().flatten()

  def points(self, pos_xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """各格中心在 pos_xy、yaw 所在坐标系中的位置 [B, 6400, 2]。"""
    return rotate_xy(self.xy, yaw) + pos_xy.unsqueeze(1)

  def navigation_map(self, height: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """[B, 6400] 相对脚下地面的高度 → [B, 2, 40, 40]：高度（截断到 ±1 m）、是否看到过。

    0.2 m 一格，取格内最高点。[自定]
    """
    grid = torch.where(seen, height.clamp(-1.0, 1.0), -2.0)
    grid = grid.view(-1, 1, self.size, self.size)
    grid = torch.nn.functional.max_pool2d(grid, 2)
    seen = grid > -1.5
    return torch.cat([torch.where(seen, grid, 0.0), seen.float()], dim=1)

  def rear_seen(self, seen: torch.Tensor) -> torch.Tensor:
    """[B, 6400] → [B]，身后一块地面中看到过的比例，用来限制后退速度。

    范围约为机身宽、从狗中心往后 0.8 m：中心到尾部约 0.28 m，再留约 0.5 m 停下来。
    """
    return seen[:, self._rear_cells].float().mean(dim=-1)

  def rays(self, height: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """[B, 6400] 高度 → [B, 60] 各方向到最近的不可通行格子的距离，没有则为 3 m。

    比周围 3 × 3 格中最低处高出 step_limit 以上的格子不可通行。没看到的格子不算障碍。
    贴近障碍时，它前面的地面落在雷达盲区里，周围没有低处可比，因此 near_range 内比脚下
    地面高 near_height 以上的格子也算不可通行。两个数值使最陡的斜坡（0.6 m × 0.5 = 0.3 m）
    不被误判，又低于最矮的障碍 0.4 m。
    """
    shape = (-1, 1, self.size, self.size)
    low = torch.where(seen, height, 1e3).view(shape)
    low = -torch.nn.functional.max_pool2d(-low, 3, stride=1, padding=1)
    blocked = height - low.flatten(1) > self.step_limit
    blocked = seen & (blocked | (self._near & (height > self.near_height)))
    hit = blocked[:, self._ray_cells].view(-1, self.num_rays, len(self._ranges))
    first = self._ranges[hit.float().argmax(dim=-1)]
    return torch.where(hit.any(dim=-1), first, self.max_range)
