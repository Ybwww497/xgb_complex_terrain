"""裁判：每局的起点终点、真值地图，以及奖励和终止条件共用的真值量。

这里的内容只用于奖励、终止、critic 和评估指标，不进入 actor（方案第 2 节"真值使用规则"）。
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz
from perception.mapping import LocalGrid

from .rooms import CELLS, RES, SIZE

REACH = 0.5  # m，到达半径 [SEA go2_pos_config.py:reach_pos_target_tight_config]
HISTORY = 20  # 步，即 2 s [SEA pos_hist]：每 0.2 s 记一次，共 10 次


class TruthMap:
  """所有房间拼成的真值高度图。"""

  def __init__(self, env: ManagerBasedRlEnv) -> None:
    patches = env.scene.terrain.flat_patches
    rows, cols = patches["ground"].shape[:2]

    def stitch(z: torch.Tensor) -> torch.Tensor:  # [行, 列, 格数²] → [行 × 格, 列 × 格]
      z = z.view(rows, cols, CELLS, CELLS).transpose(1, 2)
      return z.reshape(rows * CELLS, cols * CELLS)

    self.ground = stitch(patches["ground"][..., 2])
    """地面高度，不含障碍物。"""
    self.top = stitch(patches["top"][..., 2])
    """含障碍物和墙。"""
    self._corner = -0.5 * SIZE * torch.tensor([rows, cols], device=env.device)

  def lookup(
    self, height: torch.Tensor, xy_w: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """返回（高度，是否在场地内）。"""
    cell = ((xy_w - self._corner) / RES).floor().long()
    limit = torch.tensor(height.shape, device=height.device)
    inside = ((cell >= 0) & (cell < limit)).all(dim=-1)
    cell = torch.where(inside.unsqueeze(-1), cell, 0)
    return height[cell[..., 0], cell[..., 1]], inside

  def normal(self, xy_w: torch.Tensor) -> torch.Tensor:
    """地面法向，由前后左右各 0.3 m（约半个机身长）处的高差估计。[自定]"""
    d = 0.3
    offsets = torch.tensor([[d, 0], [-d, 0], [0, d], [0, -d]], device=xy_w.device)
    z, _ = self.lookup(self.ground, xy_w.unsqueeze(1) + offsets)
    slope_x, slope_y = (z[:, 0] - z[:, 1]) / (2 * d), (z[:, 2] - z[:, 3]) / (2 * d)
    normal = torch.stack([-slope_x, -slope_y, torch.ones_like(slope_x)], dim=-1)
    return torch.nn.functional.normalize(normal, dim=-1)


class NavState:
  def __init__(self, env: ManagerBasedRlEnv) -> None:
    n, device = env.num_envs, env.device
    self._env = env
    self.robot = env.scene["robot"]
    self.truth = TruthMap(env)
    self.grid = LocalGrid(device)
    self.goal_w = torch.zeros(n, 3, device=device)
    self.pair = torch.zeros(n, dtype=torch.long, device=device)
    """当前用的是房间里的第几对起点终点。"""
    self.fixed_pair: torch.Tensor | None = None
    """评估用：[N] 指定每个环境的起点终点对和朝向，使各方法的场景相同。"""
    self.distance = torch.zeros(n, device=device)
    self.goal_b = torch.zeros(n, 2, device=device)
    self.rays = torch.zeros(n, LocalGrid.num_rays, device=device)
    self.history = torch.zeros(n, HISTORY, 2, device=device)
    """最近 2 s 的水平位置，第 0 个最早。"""
    self.reach_steps = torch.zeros(n, device=device)
    self.static_steps = torch.zeros(n, device=device)
    self._updated = -1

  def place(self, env_ids: torch.Tensor) -> None:
    """重置：从当前房间预选的起点终点里挑一对，随机朝向。"""
    terrain, n = self._env.scene.terrain, len(env_ids)
    patches = terrain.flat_patches
    if self.fixed_pair is None:
      pair = torch.randint(patches["start"].shape[2], (n,), device=env_ids.device)
      yaw = (torch.rand(n, device=env_ids.device) * 2.0 - 1.0) * torch.pi
    else:
      pair = self.fixed_pair[env_ids]
      yaw = pair * 2.399963  # 黄金角，让朝向均匀且可重复
    room = (terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids], pair)
    start, goal = patches["start"][room], patches["goal"][room]
    self.pair[env_ids], self.goal_w[env_ids] = pair, goal
    self.history[env_ids] = start[:, None, :2]
    self.reach_steps[env_ids] = self.static_steps[env_ids] = 0.0

    pose = self.robot.data.default_root_state[env_ids, :7].clone()
    pose[:, :2] = start[:, :2]
    pose[:, 2] += start[:, 2] + 0.03  # m，略高于地面 [现有] 0.01 ~ 0.05
    zero = torch.zeros_like(yaw)
    pose[:, 3:7] = quat_from_euler_xyz(zero, zero, yaw)
    self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    self.robot.write_root_link_velocity_to_sim(
      torch.zeros(n, 6, device=yaw.device), env_ids=env_ids
    )

  # 真值量。

  def relative_goal(self) -> torch.Tensor:
    """终点在机身偏航系中的位置 [B, 2]。"""
    data = self.robot.data
    d = self.goal_w[:, :2] - data.root_link_pos_w[:, :2]
    c, s = torch.cos(data.heading_w), torch.sin(data.heading_w)
    return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], dim=-1)

  def local_view(self) -> tuple[torch.Tensor, torch.Tensor]:
    """真值版的导航地图和射线，格式与 Perception.local_view 的前两项相同。"""
    data, truth = self.robot.data, self.truth
    xy = data.root_link_pos_w[:, :2]
    height, seen = truth.lookup(truth.top, self.grid.points(xy, data.heading_w))
    height = height - truth.lookup(truth.ground, xy)[0].unsqueeze(-1)
    return self.grid.navigation_map(height, seen), self.grid.rays(height, seen)

  def update(self) -> NavState:
    """每个导航步更新一次；同一步内重复调用不做任何事。"""
    step = self._env.common_step_counter
    if step == self._updated:
      return self
    self._updated = step
    data, dt = self.robot.data, self._env.step_dt
    self.goal_b = self.relative_goal()
    self.distance = self.goal_b.norm(dim=-1)
    self.rays = self.local_view()[1]

    # 原地不动 [SEA check_termination]：几乎没速度，或 2 s 内位移不到 0.2 m；前 6 s 不算。
    xy = data.root_link_pos_w[:, :2]
    slow = data.root_link_lin_vel_b[:, :2].norm(dim=-1) < 0.1
    slow &= data.root_link_ang_vel_b[:, 2].abs() < 0.1
    slow |= (xy - self.history[:, 0]).norm(dim=-1) < 0.2
    static = slow & self.warmed_up & ~self.near_goal
    self.static_steps += static
    self.reach_steps += self.near_goal
    self.static_time, self.reach_time = self.static_steps * dt, self.reach_steps * dt
    self.moved = (self.history - xy.unsqueeze(1)).norm(dim=-1).max(dim=-1).values
    self.history = torch.cat([self.history[:, 1:], xy.unsqueeze(1)], dim=1)
    return self

  @property
  def near_goal(self) -> torch.Tensor:
    return self.distance < REACH

  @property
  def warmed_up(self) -> torch.Tensor:
    """开局已超过总时长的 10%（6 s）。[SEA not_just_reset]"""
    return self._env.episode_length_buf > 0.1 * self._env.max_episode_length

  def tilt_cos(self) -> torch.Tensor:
    """机身竖直方向与所在地形法向夹角的余弦。"""
    data = self.robot.data
    normal = self.truth.normal(data.root_link_pos_w[:, :2])
    return quat_apply_inverse(data.root_link_quat_w, normal)[:, 2]
