"""导航环境的重置、观测、奖励、终止条件和课程（方案 8.2、8.6、8.7 节）。

奖励按 [SEA legged_robot_pos.py:_reward_*] 的思路重写，数值取自 [SEA go2_pos_config.py]。
"""

from __future__ import annotations

import math

import torch

from mjlab.envs import ManagerBasedRlEnv

from mjlab.envs.mdp import time_out  # noqa: F401

from .state import NavState

ACTION = "velocity"


# 重置。


class place_robot_and_goal:
  """创建裁判 env.nav，并在每局开始时放置狗和终点。"""

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    del cfg
    env.nav = NavState(env)

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    env.nav.place(env_ids)


# 可部署的观测，给 actor。


def last_joint_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.get_term(ACTION).joints.raw_action


def velocity_command(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.get_term(ACTION).command


def estimated_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.get_term(ACTION).velocity


def nav_map(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[2, 40, 40]。刚重置的狗还没有快照，用当前的。本项必须排在其他导航观测之前。"""
  term = env.action_manager.get_term(ACTION)
  fresh = env.episode_length_buf == 0
  if fresh.any():
    term.snapshot(fresh)
  return term.nav_map


def nav_rays(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.get_term(ACTION).nav_rays


def nav_goal(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.get_term(ACTION).nav_goal


# 真值观测，给 critic。


def true_map(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.nav.local_view()[0]


def true_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_link_lin_vel_b


def true_angular_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_link_ang_vel_b


def true_goal(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.nav.relative_goal()


# 奖励，全部使用真值。


def _reach_bonus(distance: torch.Tensor) -> torch.Tensor:
  return 1.0 / (1.0 + 2.0 * distance.square())


def _within(nav: NavState, fov_deg: float) -> torch.Tensor:
  """总视角 fov_deg 内的射线。"""
  angle = torch.atan2(nav.grid.angles.sin(), nav.grid.angles.cos()).abs()
  return angle <= math.radians(fov_deg / 2.0) + 1e-4


def velo_dir(env: ManagerBasedRlEnv) -> torch.Tensor:
  """朝终点前进，越近越高。"""
  nav = env.nav.update()
  alignment = (nav.goal_b[:, 0] / (nav.distance + 1e-4)).clamp(min=0.0)
  forward = nav.robot.data.root_link_lin_vel_b[:, 0].clamp(min=0.0)
  speed = torch.minimum(alignment * forward, nav.distance.clamp(max=0.5))
  return speed + _reach_bonus(nav.distance)


def reach_goal(env: ManagerBasedRlEnv) -> torch.Tensor:
  nav = env.nav.update()
  return _reach_bonus(nav.distance) * nav.near_goal


def close_obst_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  """朝开阔方向走，离障碍近时限速。到终点后改为靠近奖励。"""
  nav = env.nav.update()
  clearance = nav.rays[:, _within(nav, 240.0)].min(dim=-1).values  # SEA 只看 ±120°
  # 5 条射线（30°）平滑后最开阔的方向；轻微偏向正前方。
  rays = nav.rays.clamp(max=2.0).unsqueeze(1)
  rays = torch.nn.functional.pad(rays, (2, 2), mode="circular")
  opening = torch.nn.functional.avg_pool1d(rays, 5, stride=1).squeeze(1)
  angle = torch.atan2(nav.grid.angles.sin(), nav.grid.angles.cos()).abs()
  score = torch.where(_within(nav, 150.0), opening, -1.0) - 0.001 * angle
  alignment = angle[score.argmax(dim=-1)].cos().clamp(min=0.0)
  forward = nav.robot.data.root_link_lin_vel_b[:, 0].clamp(min=0.0)
  limit = clearance.clamp(max=0.5)
  reward = alignment * torch.minimum(forward, limit) - 0.2 * (forward - limit).clamp(min=0)
  return torch.where(nav.near_goal, _reach_bonus(nav.distance), reward.clamp(min=0.0))


def stuck(env: ManagerBasedRlEnv) -> torch.Tensor:
  """在死角里不动；到终点后则惩罚乱动。"""
  nav = env.nav.update()
  velocity = nav.robot.data.root_link_lin_vel_b
  yaw_rate = nav.robot.data.root_link_ang_vel_b[:, 2].abs()
  dead_end = nav.rays[:, _within(nav, 120.0)].max(dim=-1).values < 1.0
  no_escape = dead_end & ((velocity[:, 0] > 0.0) | (yaw_rate < 1.0))
  trapped = (no_escape.float() + dead_end.float()) * (nav.moved < 0.1) * nav.warmed_up
  moving = yaw_rate + velocity[:, :2].clamp(max=0.5).abs().sum(dim=-1)
  return torch.where(nav.near_goal, moving, trapped)


def _touching(env: ManagerBasedRlEnv, sensor: str, threshold: float) -> torch.Tensor:
  """[B, 几何体数] 本导航步内与障碍物的接触力是否超过阈值。只统计障碍物，不含地面和台阶。"""
  force = env.scene[sensor].data.force_history.norm(dim=-1).max(dim=-1).values
  # 第一步不算 [SEA initial_]。
  return (force > threshold) & (env.episode_length_buf > 1).unsqueeze(-1)


def collision(env: ManagerBasedRlEnv, sensor: str) -> torch.Tensor:
  data = env.scene["robot"].data
  speed = data.root_link_lin_vel_b[:, :2].square().sum(dim=-1)
  speed = speed + data.root_link_ang_vel_b[:, 2].square()
  # 每个部位：通用权重 1 + 部位权重 10。[SEA collision_config]
  count = _touching(env, sensor, 0.1).sum(dim=-1)
  return (1.0 + 4.0 * speed) * 11.0 * count


def hit(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.termination_manager.get_term("hard_collision").float()


def ang_vel_xy(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_link_ang_vel_b[:, :2].square().sum(dim=-1)


# 结束条件。


def success(env: ManagerBasedRlEnv, seconds: float) -> torch.Tensor:
  return env.nav.update().reach_time >= seconds - 1e-3


def standing_still(env: ManagerBasedRlEnv, seconds: float) -> torch.Tensor:
  return env.nav.update().static_time >= seconds - 1e-3


def hard_collision(env: ManagerBasedRlEnv, sensor: str) -> torch.Tensor:
  """机身撞到障碍物，力 > 1 N。[SEA check_termination]"""
  return _touching(env, sensor, 1.0).any(dim=-1)


def fell_over(env: ManagerBasedRlEnv, min_cos: float) -> torch.Tensor:
  return env.nav.tilt_cos() < min_cos


# 课程。


def room_levels(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
  """结束时离终点 < 0.5 m 升一级，> 2 m 降一级。[SEA _update_terrain_curriculum]"""
  terrain = env.scene.terrain
  if env.common_step_counter > 0:
    distance = env.nav.update().distance[env_ids]
    terrain.update_env_origins(env_ids, distance < 0.5, distance > 2.0)
  levels = terrain.terrain_levels.float()
  names = [n.rsplit("_", 1)[0] for n in terrain.cfg.terrain_generator.sub_terrains]
  result = {"mean": levels.mean()}
  for ground in dict.fromkeys(names):
    columns = [i for i, name in enumerate(names) if name == ground]
    mine = torch.isin(terrain.terrain_types, torch.tensor(columns, device=env.device))
    if mine.any():
      result[ground] = levels[mine].mean()
  return result
