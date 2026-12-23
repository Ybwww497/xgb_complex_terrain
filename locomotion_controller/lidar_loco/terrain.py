"""稀疏高障碍地形（方案 6.2 节）：让运控见过"高度图里的墙"，不是训练它避障。"""

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane


@dataclass(kw_only=True)
class SparseObstaclesTerrainCfg(SubTerrainCfg):
  # 数值均为 [自定]，箱子高度范围见方案 6.2 节。
  num_boxes: tuple[int, int] = (2, 8)  # 最低难度、最高难度
  box_width: float = 0.5
  box_height: tuple[float, float] = (0.4, 1.0)
  spawn_clearance: float = 1.3  # 箱子中心到出生点；出生点还会随机偏移 ±0.5 m
  box_spacing: float = 1.5  # 箱子中心之间

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    center = np.array(self.size) / 2.0
    plane = make_plane(body, self.size, 0.0, center_zero=False)[0]
    geometries = [TerrainGeometry(geom=plane, color=(0.5, 0.5, 0.5, 1.0))]
    low, high = self.num_boxes
    target = round(low + difficulty * (high - low))
    placed: list[np.ndarray] = []
    for _ in range(1000):
      if len(placed) == target:
        break
      xy = rng.uniform(0.5, np.array(self.size) - 0.5)
      if np.linalg.norm(xy - center) < self.spawn_clearance:
        continue
      if any(np.linalg.norm(xy - p) < self.box_spacing for p in placed):
        continue
      placed.append(xy)
      height, yaw = rng.uniform(*self.box_height), rng.uniform(0.0, np.pi / 2)
      half = self.box_width / 2.0
      geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(half, half, height / 2.0),
        pos=(xy[0], xy[1], height / 2.0),
        quat=(np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)),
      )
      geometries.append(TerrainGeometry(geom=geom, color=(0.8, 0.4, 0.2, 1.0)))
    return TerrainOutput(origin=np.array([*center, 0.0]), geometries=geometries)
