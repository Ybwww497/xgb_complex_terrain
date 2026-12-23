"""导航场景：10 × 10 m 的房间（方案 8.1 节）。

每个房间：四面墙 + 一种地面 + 随机障碍物 + 预先选好的起点终点对。
障碍物放在单独的 body "obstacles" 下，和地面分开，便于区分"撞障碍"和"踩台阶"。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Literal

import mujoco
import numpy as np
from scipy import ndimage

from mjlab.terrains import SubTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import (
  FlatPatchSamplingCfg,
  TerrainGeometry,
  TerrainOutput,
)

SIZE = 10.0  # m [SEA 论文 p5]
RES = 0.1  # m [SEA place_robot_and_goal]
CELLS = round(SIZE / RES)
BLOCK = 0.5  # m，障碍物方块边长 [SEA terrain.py]
OBSTACLES = "obstacles"
PAIRS = 64  # 每个房间预选的起点终点对数 [自定]
CLEARANCE = 0.5  # m，起点、终点、必经之路的中线到障碍的最小距离 [SEA] 5 格 × 0.1 m
DISTANCE = (3.5, 10.0)  # m，起终点直线距离 [SEA] 35 格 × 0.1 m；上限见方案第 7 节
LEVELS = 10  # [SEA go2_pos_config.py:terrain]

# 台阶和斜坡做成横贯房间的"梁"或"沟"：上去（下去）、平台、下来（上来）。均为 [自定]。
RAMP = 1.5  # m，一侧台阶或斜坡的水平长度
PLATFORM = 2.0  # m
STEP_WIDTH = 0.3  # m [现有] 与运控训练的台阶相同
MAX_STEP = 0.1  # m [现有] 运控的训练范围
MAX_SLOPE = 0.5  # 坡度（约 27°），运控训练到 1.0 [现有]，这里留余量
ROUGH = (0.02, 0.10)  # m [现有] 与运控的 random_rough 相同

_WALL_COLOR = (0.35, 0.35, 0.4, 1.0)
_BLOCK_COLOR = (0.8, 0.4, 0.2, 1.0)
_GROUND_COLOR = (0.5, 0.55, 0.6, 1.0)


def _centers() -> np.ndarray:
  return (np.arange(CELLS) + 0.5) * RES


def far_from(blocked: np.ndarray, distance: float) -> np.ndarray:
  """到最近障碍物表面的距离不小于 distance 的格子。"""
  return ndimage.distance_transform_edt(~blocked) * RES - RES / 2 >= distance


@dataclass(kw_only=True)
class RoomCfg(SubTerrainCfg):
  ground: Literal["flat", "stairs", "slope", "rough"] = "flat"
  # 只用来让 TerrainGenerator 预留空间；内容由 function 填写。
  # ground、top 是每格的地面高度和含障碍物的表面高度，供真值地图使用。
  flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
    default_factory=lambda: {
      "start": FlatPatchSamplingCfg(num_patches=PAIRS),
      "goal": FlatPatchSamplingCfg(num_patches=PAIRS),
      "ground": FlatPatchSamplingCfg(num_patches=CELLS**2),
      "top": FlatPatchSamplingCfg(num_patches=CELLS**2),
    }
  )

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    level = round(difficulty * (LEVELS - 1))
    geoms, ground, level_ground = self._make_ground(spec, difficulty, rng)
    for _ in range(500):
      blocks = _sample_blocks(level, rng)
      cells = np.kron(blocks, np.ones((round(BLOCK / RES),) * 2))
      pairs = _sample_pairs(cells > 0, level_ground, rng)
      if pairs is not None:
        break
    else:
      raise RuntimeError(f"第 {level} 级房间连续 500 次都没有合格的起点终点")

    # 墙和障碍物。
    body = _obstacle_body(spec)
    top = ground.copy()
    n = round(BLOCK / RES)
    low = float(ground.min()) - 0.5
    for i, j in np.argwhere(blocks > 0):
      area = np.s_[i * n : (i + 1) * n, j * n : (j + 1) * n]
      height = float(ground[area].max() + blocks[i, j])
      top[area] = height
      if min(i, j) == 0 or max(i, j) == len(blocks) - 1:
        continue  # 墙用整块几何体，见下。
      center = ((i + 0.5) * BLOCK, (j + 0.5) * BLOCK)
      geoms.append(_box(body, center, (BLOCK, BLOCK), low, height, _BLOCK_COLOR))
    wall = float(ground.max()) + 1.0  # 1 m [SEA create_room]
    edge, mid = BLOCK / 2, SIZE / 2
    top[:n], top[-n:], top[:, :n], top[:, -n:] = wall, wall, wall, wall
    for x, y, sx, sy in (
      (edge, mid, BLOCK, SIZE),
      (SIZE - edge, mid, BLOCK, SIZE),
      (mid, edge, SIZE, BLOCK),
      (mid, SIZE - edge, SIZE, BLOCK),
    ):
      geoms.append(_box(body, (x, y), (sx, sy), low, wall, _WALL_COLOR))

    near_max = ndimage.maximum_filter(ground, size=7)  # 脚印范围内的最高点
    x, y = np.meshgrid(_centers(), _centers(), indexing="ij")

    def points(cells: np.ndarray) -> np.ndarray:
      xy = (cells + 0.5) * RES
      return np.column_stack([xy, near_max[cells[:, 0], cells[:, 1]]])

    patches = {
      "start": points(pairs[0]),
      "goal": points(pairs[1]),
      "ground": np.column_stack([x.ravel(), y.ravel(), ground.ravel()]),
      "top": np.column_stack([x.ravel(), y.ravel(), top.ravel()]),
    }
    return TerrainOutput(
      origin=patches["start"][0], geometries=geoms, flat_patches=patches
    )

  def _make_ground(self, spec, difficulty: float, rng: np.random.Generator):
    """返回（几何体, 各格地面高度, 可以放起点终点的格子）。"""
    body = spec.body("terrain")
    everywhere = np.ones((CELLS, CELLS), dtype=bool)
    if self.ground == "flat":
      geom = _box(body, (SIZE / 2,) * 2, (SIZE,) * 2, -1.0, 0.0, _GROUND_COLOR)
      return [geom], np.zeros((CELLS, CELLS)), everywhere

    if self.ground == "rough":
      amplitude = ROUGH[0] + difficulty * (ROUGH[1] - ROUGH[0])
      nodes = rng.integers(0, round(amplitude / 0.02) + 1, (CELLS + 1,) * 2) * 0.02
      geom = _hfield(spec, body, nodes)
      ground = (nodes[1:, 1:] + nodes[1:, :-1] + nodes[:-1, 1:] + nodes[:-1, :-1]) / 4
      return [geom], ground, everywhere

    sign = rng.choice([-1.0, 1.0])  # 沟或梁
    along_x = rng.random() < 0.5
    begin = (SIZE - PLATFORM) / 2 - RAMP

    def progress(x: np.ndarray) -> np.ndarray:
      """0：外侧平地；1：中间平台。"""
      inward = np.minimum(x, SIZE - x) - begin
      return np.clip(inward / RAMP, 0.0, 1.0)

    if self.ground == "slope":
      height = sign * difficulty * MAX_SLOPE * RAMP
      nodes_1d = height * progress(np.arange(CELLS + 1) * RES)
      nodes = np.repeat(nodes_1d[:, None], CELLS + 1, axis=1)
      ground = np.repeat((nodes_1d[1:, None] + nodes_1d[:-1, None]) / 2, CELLS, axis=1)
      geoms = [_hfield(spec, body, nodes if along_x else nodes.T)]
    else:
      count = round(RAMP / STEP_WIDTH)
      step = sign * difficulty * MAX_STEP
      # 第 k 级台阶的边界和高度；中间平台与最高一级台阶等高。
      edges = [0.0] + [begin + k * STEP_WIDTH for k in range(count)]
      edges += [SIZE - e for e in reversed(edges)]
      heights = [k * step for k in range(count + 1)]
      heights += heights[-2::-1]
      geoms, low = [], min(heights) - 1.0
      ground_1d = np.zeros(CELLS)
      for a, b, h in zip(edges[:-1], edges[1:], heights, strict=True):
        ground_1d[(_centers() > a) & (_centers() < b)] = h
        center, size = ((a + b) / 2, SIZE / 2), (b - a, SIZE)
        if not along_x:
          center, size = center[::-1], size[::-1]
        geoms.append(_box(body, center, size, low, h, _GROUND_COLOR))
      ground = np.repeat(ground_1d[:, None], CELLS, axis=1)
    # 起点终点离坡道、台阶边缘至少 0.4 m，保证狗站在平处。
    p = progress(_centers())
    ramp = np.repeat(((p > 0) & (p < 1))[:, None], CELLS, axis=1)
    flat = far_from(ramp, 0.4)
    return (geoms, ground, flat) if along_x else (geoms, ground.T, flat.T)


def _sample_blocks(level: int, rng: np.random.Generator) -> np.ndarray:
  """20 × 20 个方块位置上的障碍高度，0 为空地。四周一圈是墙。

  思路同 [SEA custom_terrain.py:add_obstacles]：若干团 2 ~ 3 格的障碍加若干单格。
  SEA-Nav 第 k 级放 k 团 + 5k 个单格，高难度下留不出 1.0 m 宽的通道，这里减少。[自定]
  """
  n = round(SIZE / BLOCK)
  room = np.zeros((n, n))
  shapes = [int(rng.integers(2, 4)) for _ in range(1 + level)] + [1] * (1 + level)
  for count in shapes:
    height = rng.uniform(0.4, 1.0)  # m，方案 8.1 节
    cells = [tuple(rng.integers(1, n - 1, 2))]
    while len(cells) < count:
      i, j = cells[rng.integers(len(cells))]
      di, dj = ((0, 1), (0, -1), (1, 0), (-1, 0))[rng.integers(4)]
      cell = (i + di, j + dj)
      if 0 < cell[0] < n - 1 and 0 < cell[1] < n - 1 and cell not in cells:
        cells.append(cell)
    for cell in cells:
      room[cell] = max(room[cell], height)
  room[0], room[-1], room[:, 0], room[:, -1] = 1.0, 1.0, 1.0, 1.0
  return room


def _sample_pairs(
  blocked: np.ndarray, level_ground: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray] | None:
  """选 PAIRS 对起点终点（格子下标）。选不满说明房间不合格，返回 None。"""
  passable = far_from(blocked, CLEARANCE)
  # 只在至少 1.0 m 宽的通道内连通才算有路可走。
  region, _ = ndimage.label(passable, structure=np.ones((3, 3)))
  cells = np.argwhere(passable & level_ground)
  if len(cells) < 2:
    return None
  a, b = cells[rng.integers(len(cells), size=(2, 20 * PAIRS))]
  distance = np.linalg.norm(a - b, axis=1) * RES
  ok = (distance >= DISTANCE[0]) & (distance <= DISTANCE[1])
  ok &= region[a[:, 0], a[:, 1]] == region[b[:, 0], b[:, 1]]
  # 连线上必须有障碍。
  t = np.linspace(0.0, 1.0, 2 * CELLS)[None, :, None]
  line = np.rint(a[:, None] * (1 - t) + b[:, None] * t).astype(int)
  ok &= blocked[line[..., 0], line[..., 1]].any(axis=1)
  index = np.flatnonzero(ok)[:PAIRS]
  return (a[index], b[index]) if len(index) == PAIRS else None


def _obstacle_body(spec: mujoco.MjSpec) -> mujoco.MjsBody:
  return spec.body(OBSTACLES) or spec.worldbody.add_body(name=OBSTACLES)


def _box(body, center, size, low: float, high: float, color) -> TerrainGeometry:
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(*center, (low + high) / 2),
    size=(size[0] / 2, size[1] / 2, (high - low) / 2),
    mass=0.0,
    rgba=color,
  )
  return TerrainGeometry(geom=geom)


def _hfield(spec, body, nodes: np.ndarray) -> TerrainGeometry:
  """nodes[i, j] 是 (i × 0.1, j × 0.1) 处的高度。"""
  low, height = float(nodes.min()), max(float(np.ptp(nodes)), 1e-3)
  data = ((nodes - low) / height).T  # MuJoCo 的行沿 y、列沿 x
  hfield = spec.add_hfield(
    name=f"room_{uuid.uuid4().hex}",
    size=[SIZE / 2, SIZE / 2, height, 1.0],
    nrow=CELLS + 1,
    ncol=CELLS + 1,
    userdata=np.ascontiguousarray(data).ravel().astype(np.float32).tolist(),
  )
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_HFIELD,
    hfieldname=hfield.name,
    pos=(SIZE / 2, SIZE / 2, low),
    rgba=_GROUND_COLOR,
  )
  return TerrainGeometry(geom=geom, hfield=hfield)


def rooms_generator_cfg(seed: int | None = None) -> TerrainGeneratorCfg:
  """10 级 × 10 列：平地 4 列，台阶和斜坡各 2 列，起伏地面 2 列（方案 8.1 节）。"""
  columns = {"flat": 4, "stairs": 2, "slope": 2, "rough": 2}
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=True,
    size=(SIZE, SIZE),
    num_rows=LEVELS,
    color_scheme="none",
    sub_terrains={
      f"{ground}_{k}": RoomCfg(ground=ground)
      for ground, count in columns.items()
      for k in range(count)
    },
  )
