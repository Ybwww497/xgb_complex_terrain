"""导航环境的配置（方案第 8 节）。机器人、雷达、域随机化沿用新运控的环境。"""

from __future__ import annotations

from dataclasses import replace

import mujoco

from lidar_loco.env_cfgs import lidar_loco_env_cfg
from lidar_loco.env_cfgs import robot_spec as lidar_robot_spec
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from xgb_ct.env_cfgs import SHANK_GEOMS, THIGH_GEOMS, TRUNK_GEOMS
from xgb_ct.xgb_constants import BASE_BODY

from . import mdp
from .action import LOCO_STEPS, NavActionCfg
from .rooms import OBSTACLES, rooms_generator_cfg

HISTORY = 10  # 帧，1 s [SEA go2_pos_config.py:his_len]


def _robot_spec() -> mujoco.MjSpec:
  """把模型里狗的初始位置挪到场地外。

  原点是四个房间的墙角，mjlab 建模时会在那里算出上百个接触，超出接触数上限而报错。
  每局开始时 place_robot_and_goal 会重新放置狗，不受影响。
  """
  spec = lidar_robot_spec()
  base = spec.body(BASE_BODY)
  base.pos = (-60.0, 0.0, base.pos[2])
  return spec


def _obstacle_contact(name: str, geoms: tuple[str, ...], steps: int) -> ContactSensorCfg:
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(mode="geom", entity="robot", pattern=geoms),
    secondary=ContactMatch(mode="body", pattern=OBSTACLES),
    fields=("found", "force"),
    history_length=steps,
  )


def nav_env_cfg(checkpoint: str = "") -> ManagerBasedRlEnvCfg:
  """checkpoint 是冻结的运控权重。"""
  cfg = lidar_loco_env_cfg()
  cfg.decimation *= LOCO_STEPS
  cfg.episode_length_s = 60.0  # [SEA]
  cfg.scene.num_envs = 2048  # [SEA]
  cfg.scene.terrain.terrain_generator = rooms_generator_cfg()
  cfg.scene.terrain.max_init_terrain_level = 2  # [自定] 从容易的开始

  cfg.scene.entities["robot"].spec_fn = _robot_spec

  # 传感器只留雷达；另加两组"与障碍物的接触"。
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name == "lidar") + (
    _obstacle_contact("body_hits", TRUNK_GEOMS, cfg.decimation),
    _obstacle_contact(
      "all_hits", TRUNK_GEOMS + THIGH_GEOMS + SHANK_GEOMS, cfg.decimation
    ),
  )

  cfg.actions = {
    mdp.ACTION: NavActionCfg(
      joint_pos=cfg.actions["joint_pos"], checkpoint=checkpoint
    )
  }
  cfg.commands = {}
  cfg.metrics = {}

  # 摩擦、质心、编码器偏差的随机化保留。SEA-Nav 的推搡没有启用，这里也去掉。
  cfg.events.pop("push_robot")
  cfg.events["reset_base"] = EventTermCfg(func=mdp.place_robot_and_goal, mode="reset")

  # 运控的两组观测原样保留（含噪声和历史），只把"指令"和"上次动作"改接到导航动作项。
  proprio = cfg.observations["deploy_proprio"]
  loco_map = cfg.observations["deploy_map"]
  proprio.terms = {
    **proprio.terms,
    "command": ObservationTermCfg(func=mdp.velocity_command),
    "actions": ObservationTermCfg(func=mdp.last_joint_action),
  }
  # 突发错位、整图失效等误差只用来训练运控（方案 5.5 节）；测距、陀螺仪等噪声保留。
  params = loco_map.terms["heights"].params
  params["perception"] = replace(params["perception"], map_errors=False)

  def history(terms: dict[str, ObservationTermCfg]) -> ObservationGroupCfg:
    return ObservationGroupCfg(
      terms=terms, enable_corruption=True, history_length=HISTORY
    )

  command = ObservationTermCfg(func=mdp.velocity_command)
  gravity, ang_vel = proprio.terms["projected_gravity"], proprio.terms["base_ang_vel"]
  cfg.observations = {
    "deploy_proprio": proprio,  # 必须排在最前：定位和建图在这两组里刷新
    "deploy_map": loco_map,
    "nav_map": ObservationGroupCfg(terms={"map": ObservationTermCfg(func=mdp.nav_map)}),
    "nav_rays": ObservationGroupCfg(
      terms={"rays": ObservationTermCfg(func=mdp.nav_rays)}
    ),
    # 14 维 × 10 帧（方案 8.2 节）。
    "nav_state": history(
      {
        "gravity": replace(gravity),
        "ang_vel": replace(ang_vel),
        "velocity": ObservationTermCfg(func=mdp.estimated_velocity),
        "command": command,
        "goal": ObservationTermCfg(func=mdp.nav_goal),
      }
    ),
    # critic：同样的结构，无噪声真值。
    "true_map": ObservationGroupCfg(
      terms={"map": ObservationTermCfg(func=mdp.true_map)}
    ),
    "true_state": history(
      {
        "gravity": replace(gravity, noise=None),
        "ang_vel": ObservationTermCfg(func=mdp.true_angular_velocity),
        "velocity": ObservationTermCfg(func=mdp.true_velocity),
        "command": replace(command),
        "goal": ObservationTermCfg(func=mdp.true_goal),
      }
    ),
  }

  # 权重取自 [SEA go2_pos_config.py:rewards]。mjlab 会再乘以步长 0.1 s。
  cfg.rewards = {
    "velo_dir": RewardTermCfg(func=mdp.velo_dir, weight=4.0),
    "reach_goal": RewardTermCfg(func=mdp.reach_goal, weight=10.0),
    "close_obst_vel": RewardTermCfg(func=mdp.close_obst_vel, weight=5.0),
    "stuck": RewardTermCfg(func=mdp.stuck, weight=-5.0),
    "collision": RewardTermCfg(
      func=mdp.collision, weight=-4.0, params={"sensor": "all_hits"}
    ),
    # SEA-Nav 为 −100，乘以 0.02 s 后每次扣 2 分；我们的步长是 0.1 s，故改为 −20。
    "termination": RewardTermCfg(func=mdp.hit, weight=-20.0),
    "ang_vel_xy": RewardTermCfg(func=mdp.ang_vel_xy, weight=-0.05),
  }

  cfg.terminations = {
    "success": TerminationTermCfg(
      func=mdp.success, params={"seconds": 3.0}, time_out=True
    ),
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "hard_collision": TerminationTermCfg(
      func=mdp.hard_collision, params={"sensor": "body_hits"}
    ),
    "fell_over": TerminationTermCfg(
      func=mdp.fell_over, params={"min_cos": 0.8}  # 约 37° [SEA fall_down]
    ),
    "standing_still": TerminationTermCfg(
      func=mdp.standing_still, params={"seconds": 3.0}
    ),
  }
  cfg.curriculum = {"room_levels": CurriculumTermCfg(func=mdp.room_levels)}
  return cfg
