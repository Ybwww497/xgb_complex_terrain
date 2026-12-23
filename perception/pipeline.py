"""把雷达、定位、建图串起来：每次扫描后更新一次（方案 5.2 ~ 5.5 节）。

只读取可部署的量：点云、陀螺仪、重力方向、关节角、估计速度。真值位姿只在
truth_ratio > 0 时使用，用来在运控训练初期帮忙拼地图（方案 5.4 节）。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import GridPatternCfg

from .lidar import LidarSensor
from .localization import DeadReckoning
from .mapping import HeightMap, LocalGrid, rotate_xy

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass
class PerceptionCfg:
  dt: float = 0.02  # s，两次扫描的间隔，即运控周期 [现有]
  range_noise: float = 0.02  # m，标准差 [自定]
  point_dropout: float = 0.05  # [自定]
  gyro_noise: float = 0.2  # rad/s，均匀 [现有]
  gyro_bias: float = 0.01  # rad/s，每局固定 [自定]
  tilt_bias: float = 0.01  # rad，横滚、俯仰每局固定误差 [自定]
  joint_noise: float = 0.01  # rad，均匀 [现有]
  truth_pos_noise: float = 0.01  # m，标准差，仅真值位姿 [自定]
  truth_yaw_noise: float = 0.005  # rad，标准差，仅真值位姿 [自定]

  # 方案 5.5 节的随机误差，只在训练运控时打开。数值均为 [自定]。
  map_errors: bool = True
  height_offset: float = 0.05  # m，整图高度偏移，每局固定
  jump_max: float = 0.1  # m，突发水平错位
  jump_interval: float = 5.0  # s，平均间隔
  delay_max_steps: int = 5  # 0 ~ 0.1 s，每局固定
  blackout_fraction: float = 0.05  # 整图失效占的时间
  blackout_duration: tuple[float, float] = (0.5, 2.0)  # s


class Perception:
  def __init__(
    self,
    cfg: PerceptionCfg,
    env: ManagerBasedRlEnv,
    foot_drop: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    lidar_name: str = "lidar",
  ) -> None:
    """foot_drop(关节角, 重力方向) 返回机身比最低的脚底高多少，由机器人一侧提供。"""
    self.cfg, self.env, self._foot_drop = cfg, env, foot_drop
    lidar = env.scene[lidar_name]
    assert isinstance(lidar, LidarSensor)
    self.lidar = lidar
    self.robot = env.scene["robot"]
    n, device = env.num_envs, env.device
    self.loc = DeadReckoning(n, device)
    self.map = HeightMap(n, device)
    self.grid = LocalGrid(device)
    self.truth_ratio = 0.0
    """用真值位姿拼地图的狗占比，由课程设置；默认 0，即全部速度推算。"""
    self.force_blackout = False
    """评估用：强制整图失效。"""

    # 与现有 terrain_scan 完全相同的 187 个点和顺序。[现有]
    grid, _ = GridPatternCfg(size=(1.6, 1.0), resolution=0.1).generate_rays(None, device)
    self._grid = grid[:, :2]
    m = len(self._grid)
    self.heights = torch.zeros(n, m, device=device)
    """机身高度 − 地面高度，m。没看到的点用脚下地面填充。"""
    self.seen = torch.zeros(n, m, dtype=torch.bool, device=device)
    self.drop = torch.zeros(n, device=device)

    lag = cfg.delay_max_steps + 1
    self._buf_h = torch.zeros(lag, n, m, device=device)
    self._buf_s = torch.zeros(lag, n, m, dtype=torch.bool, device=device)
    self._ptr = 0
    self._all = torch.arange(n, device=device)

    pattern = lidar.cfg.pattern
    k = pattern.rays_per_step
    self._frame_p = torch.zeros(n, pattern.sweeps, k, 3, device=device)
    self._frame_v = torch.zeros(n, pattern.sweeps, k, dtype=torch.bool, device=device)

    self._velocity = torch.zeros(n, 3, device=device)
    self._fresh = torch.ones(n, dtype=torch.bool, device=device)
    self._use_truth = torch.zeros(n, dtype=torch.bool, device=device)
    self._start_pos = torch.zeros(n, 3, device=device)
    self._start_yaw = torch.zeros(n, device=device)
    self._shift = torch.zeros(n, 2, device=device)  # 真值位姿累计的突发错位
    self._gyro_bias = torch.zeros(n, device=device)
    self._tilt = torch.zeros(n, 2, device=device)
    self._offset = torch.zeros(n, device=device)
    self._lag = torch.zeros(n, dtype=torch.long, device=device)
    self._blackout = torch.zeros(n, device=device)  # 剩余秒数
    self._last_scan = lidar.scan_id

  def set_velocity(self, velocity_b: torch.Tensor) -> None:
    """写入本步的估计速度，下次扫描时用它推算位置。"""
    self._velocity.copy_(velocity_b)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = self._all if env_ids is None else self._all[env_ids]
    cfg, n = self.cfg, len(ids)

    def uniform(limit: float, *shape: int) -> torch.Tensor:
      return (torch.rand(n, *shape, device=self.env.device) * 2.0 - 1.0) * limit

    self.loc.reset(ids)
    self.map.reset(ids)
    self._frame_v[ids] = False
    self._velocity[ids] = 0.0
    self._shift[ids] = 0.0
    self._blackout[ids] = 0.0
    self._fresh[ids] = True
    self._use_truth[ids] = torch.rand(n, device=self.env.device) < self.truth_ratio
    self._gyro_bias[ids] = uniform(cfg.gyro_bias)
    self._tilt[ids] = uniform(cfg.tilt_bias, 2)
    if cfg.map_errors:
      self._offset[ids] = uniform(cfg.height_offset)
      self._lag[ids] = torch.randint(
        0, cfg.delay_max_steps + 1, (n,), device=self.env.device
      )

  def refresh(self) -> None:
    """有新的扫描时更新一次；同一次扫描内重复调用不做任何事。"""
    if self.lidar.scan_id == self._last_scan:
      return
    self._last_scan = self.lidar.scan_id
    self._localize()
    self._build_map()
    self._sample_local_grid()
    self._fresh[:] = False

  # 各步骤。

  def _localize(self) -> None:
    cfg, data, dt = self.cfg, self.robot.data, self.cfg.dt
    gyro = data.root_link_ang_vel_b
    gyro = gyro + (torch.rand_like(gyro) * 2.0 - 1.0) * cfg.gyro_noise
    gyro[:, 2] += self._gyro_bias
    gravity = data.projected_gravity_b.clone()
    gravity[:, :2] += self._tilt
    self.gravity = gravity
    # 刚重置的狗：从原点开始，不积分。
    self.loc.update(self._velocity, gyro, gravity, torch.where(self._fresh, 0.0, dt))

    jump = torch.zeros_like(self._shift)
    if cfg.map_errors:
      angle = torch.rand(len(jump), device=jump.device) * 2.0 * math.pi
      size = torch.rand_like(angle) * cfg.jump_max
      size = size * (torch.rand_like(angle) < dt / cfg.jump_interval)
      jump = torch.stack([angle.cos() * size, angle.sin() * size], dim=-1)
    self.loc.pos[:, :2] += jump

    # 训练初期的真值位姿 + 噪声（方案 5.4 节）。
    pos_w, yaw_w = data.root_link_pos_w, data.heading_w
    fresh = self._fresh
    self._start_pos.copy_(torch.where(fresh.unsqueeze(-1), pos_w, self._start_pos))
    self._start_yaw.copy_(torch.where(fresh, yaw_w, self._start_yaw))
    self._shift += jump
    true_pos, true_yaw = self.true_pose()
    noisy = true_pos + torch.randn_like(true_pos) * cfg.truth_pos_noise
    noisy[:, :2] += self._shift
    yaw = true_yaw + torch.randn_like(true_yaw) * cfg.truth_yaw_noise
    use = self._use_truth
    self.loc.pos.copy_(torch.where(use.unsqueeze(-1), noisy, self.loc.pos))
    self.loc.yaw.copy_(torch.where(use, yaw, self.loc.yaw))
    delta = torch.where(use, yaw - self._yaw_of(self.loc.rot), 0.0)
    c, s = torch.cos(delta), torch.sin(delta)
    r0, r1 = self.loc.rot[:, 0].clone(), self.loc.rot[:, 1].clone()
    self.loc.rot[:, 0] = c.unsqueeze(-1) * r0 - s.unsqueeze(-1) * r1
    self.loc.rot[:, 1] = s.unsqueeze(-1) * r0 + c.unsqueeze(-1) * r1

  @staticmethod
  def _yaw_of(rot: torch.Tensor) -> torch.Tensor:
    return torch.atan2(rot[:, 1, 0], rot[:, 0, 0])

  def true_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
    """相对本局起点的真值位置和偏航。只用于训练初期和误差检查。"""
    data = self.robot.data
    d = data.root_link_pos_w - self._start_pos
    c, s = torch.cos(self._start_yaw), torch.sin(self._start_yaw)
    pos = torch.stack(
      [c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], dim=-1
    )
    yaw = data.heading_w - self._start_yaw
    return pos, torch.atan2(torch.sin(yaw), torch.cos(yaw))

  def _build_map(self) -> None:
    # 每批点用当时的位姿转换，凑满一帧再写入地图。
    points, valid = self.lidar.points_b(self.cfg.range_noise, self.cfg.point_dropout)
    points = torch.einsum("bij,bnj->bni", self.loc.rot, points)
    sweep = self.lidar.sweep
    self._frame_p[:, sweep] = points + self.loc.pos.unsqueeze(1)
    self._frame_v[:, sweep] = valid
    if sweep == self.lidar.cfg.pattern.sweeps - 1:
      self.map.recenter(self.loc.pos[:, :2])
      self.map.insert(self._frame_p.flatten(1, 2), self._frame_v.flatten(1, 2))
      self._frame_v[:] = False

  def _sample_local_grid(self) -> None:
    cfg, dt = self.cfg, self.cfg.dt
    joint_pos = self.robot.data.joint_pos_biased
    joint_pos = joint_pos + (torch.rand_like(joint_pos) * 2.0 - 1.0) * cfg.joint_noise
    self.drop.copy_(self._foot_drop(joint_pos, self.gravity))

    xy = rotate_xy(self._grid, self.loc.yaw) + self.loc.pos[:, None, :2]
    ground, seen = self.map.lookup(xy)
    height = self.loc.pos[:, 2:3] - ground + self._offset.unsqueeze(-1)
    height = torch.where(seen, height, 0.0)

    # 地图延迟。刚重置的狗把缓冲区全部填成当前值。
    lag = cfg.delay_max_steps + 1
    self._ptr = (self._ptr + 1) % lag
    fresh = self._fresh.view(1, -1, 1)
    self._buf_h.copy_(torch.where(fresh, height, self._buf_h))
    self._buf_s.copy_(torch.where(fresh, seen, self._buf_s))
    self._buf_h[self._ptr], self._buf_s[self._ptr] = height, seen
    index = (self._ptr - self._lag) % lag
    height, seen = self._buf_h[index, self._all], self._buf_s[index, self._all]

    # 整图失效：起始概率由"占比 5%、平均时长"反推。
    if cfg.map_errors:
      low, high = cfg.blackout_duration
      f = cfg.blackout_fraction
      p = dt * f / ((1.0 - f) * 0.5 * (low + high))
      r = torch.rand_like(self._blackout)
      begin = (self._blackout <= 0.0) & (r < p)
      duration = low + (high - low) * torch.rand_like(r)
      self._blackout.copy_(torch.where(begin, duration, self._blackout - dt).clamp(min=0))
      seen = seen & (self._blackout <= 0.0).unsqueeze(-1)
    if self.force_blackout:
      seen = torch.zeros_like(seen)

    self.seen.copy_(seen)
    self.heights.copy_(torch.where(seen, height, self.drop.unsqueeze(-1)))

  def to_start_frame(self, xy_w: torch.Tensor) -> torch.Tensor:
    """世界系的点换算到本局起点坐标系（起点为原点，起始朝向为 x 轴）。用来下达目标点。"""
    d = xy_w - self._start_pos[:, :2]
    c, s = torch.cos(self._start_yaw), torch.sin(self._start_yaw)
    return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], dim=-1)

  def local_view(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """导航地图 [B, 2, 40, 40]、安全层的射线 [B, 60]、身后看清的比例 [B]，见 LocalGrid。"""
    height, seen = self.map.lookup(self.grid.points(self.loc.pos[:, :2], self.loc.yaw))
    height = height - (self.loc.pos[:, 2] - self.drop).unsqueeze(-1)
    grid = self.grid
    return (
      grid.navigation_map(height, seen),
      grid.rays(height, seen),
      grid.rear_seen(seen),
    )
