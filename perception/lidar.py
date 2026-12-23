"""虚拟雷达 Livox Mid-360（方案 5.1 节）。

mjlab 的射线传感器没有单独的更新频率，每次 sim.sense() 都会计算全部射线。因此每个
0.02 s 控制步只扫一帧的 1/5，5 步凑成 0.1 s 的一帧（10 Hz）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from mjlab.sensor import RayCastSensor, RayCastSensorCfg

GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass
class Mid360PatternCfg:
  rays_per_step: int = 400
  """每个控制步的射线数，一帧为它的 sweeps 倍。[自定] 由阶段 1 的测速决定。"""
  sweeps: int = 5
  """几个控制步凑成一帧。[SEA 论文 p3] 激光 10 Hz，控制 50 Hz。"""
  pitch_deg: float = 30.0
  """向下俯仰角。[自定] 依据见方案 5.1 节的盲区估算。"""
  position: tuple[float, float, float] = (0.249, 0.0, 0.135)
  """在机身坐标系中的位置，m。[REASAN go2_filter_env_cfg.py:162]"""
  fov_deg: tuple[float, float] = (-7.0, 52.0)
  """垂直视场，Mid-360 公开规格。"""

  def directions(
    self, sweep: int, elev_shift: float, azim_shift: float, device: str
  ) -> torch.Tensor:
    """第 sweep 个 1/5 帧的射线方向（机身坐标系，单位向量）。

    用黄金分割序列让一帧内的射线均匀铺满视场；每帧随机偏移，近似 Livox 的非重复扫描。
    [自定]
    """
    total = self.rays_per_step * self.sweeps
    i = torch.arange(sweep, total, self.sweeps, device=device, dtype=torch.float64)
    u = ((i + 0.5) / total + elev_shift) % 1.0
    azim = 2.0 * math.pi * ((i * GOLDEN + azim_shift) % 1.0)
    low, high = (math.radians(a) for a in self.fov_deg)
    elev = low + (high - low) * u
    x, y, z = elev.cos() * azim.cos(), elev.cos() * azim.sin(), elev.sin()
    # 雷达坐标系绕 y 轴低头 pitch 度，得到机身坐标系。
    c, s = math.cos(math.radians(self.pitch_deg)), math.sin(math.radians(self.pitch_deg))
    return torch.stack([c * x + s * z, y, -s * x + c * z], dim=-1).float()

  def generate_rays(self, mj_model, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    del mj_model
    offsets = torch.tensor(self.position, device=device).repeat(self.rays_per_step, 1)
    return offsets, self.directions(0, 0.0, 0.0, device)


class LidarSensor(RayCastSensor):
  """每次 sense() 换一批射线方向的射线传感器。"""

  cfg: LidarSensorCfg

  def __init__(self, cfg: LidarSensorCfg) -> None:
    super().__init__(cfg)
    self.scan_id = 0
    """已完成的扫描次数，下游据此判断有没有新数据。"""
    self.sweep = 0
    """最近一次扫描是本帧的第几个 1/5。"""
    self._shift = (0.0, 0.0)

  def prepare_rays(self) -> None:
    pattern = self.cfg.pattern
    self.sweep = self.scan_id % pattern.sweeps
    if self.sweep == 0:
      self._shift = tuple(torch.rand(2).tolist())
    assert self._local_directions is not None and self._device is not None
    self._local_directions.copy_(
      pattern.directions(self.sweep, *self._shift, self._device)
    )
    super().prepare_rays()

  def postprocess_rays(self) -> None:
    super().postprocess_rays()
    self.scan_id += 1

  def points_b(
    self, range_noise: float, dropout: float
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """最近一批点（机身坐标系）和有效标记，形状 [B, N, 3]、[B, N]。"""
    dist = self.data.distances
    valid = (dist >= 0.0) & (torch.rand_like(dist) >= dropout)
    dist = dist + torch.randn_like(dist) * range_noise
    points = self._local_offsets + self._local_directions * dist.unsqueeze(-1)
    return points, valid


@dataclass
class LidarSensorCfg(RayCastSensorCfg):
  """只扫几何组 0（地形）。机器人的碰撞体必须移出组 0，否则会打到自己的腿。"""

  pattern: Mid360PatternCfg = field(default_factory=Mid360PatternCfg)
  max_distance: float = 10.0  # [自定] 覆盖局部地图即可
  include_geom_groups: tuple[int, ...] | None = (0,)

  def build(self) -> LidarSensor:
    return LidarSensor(self)
