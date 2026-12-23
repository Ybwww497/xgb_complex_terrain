"""新运控的环境（方案第 6 节）。

以现有的 xgb_rough_env_cfg 为基础，奖励、指令、域随机化、终止条件都不变，只改：
- 观测分成"可部署"（deploy_*，actor 用）和"特权"（privileged*，critic、标签用）两组；
- actor 不再使用真值线速度和真值高度图；
- 加入虚拟雷达和稀疏高障碍地形。
"""

from dataclasses import replace

import mujoco

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import ObjRef, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from perception.lidar import LidarSensorCfg
from perception.pipeline import PerceptionCfg
from xgb_ct.env_cfgs import xgb_rough_env_cfg
from xgb_ct.xgb_constants import BASE_BODY, get_spec

from . import mdp as loco_mdp
from .rl_cfg import NUM_STEPS_PER_ENV
from .terrain import SparseObstaclesTerrainCfg

HISTORY = 6  # 含当前帧 [HIM legged_robot_config.py:37]
HEIGHT_SCALE = 0.2  # [现有] 1 / terrain_scan.max_distance
OBSTACLES = "sparse_obstacles"


def _robot_spec() -> mujoco.MjSpec:
  """把狗的碰撞体移到几何组 3，雷达只扫组 0，便不会打到自己的腿。

  几何组只影响射线和显示，不影响接触。真实雷达会扫到腿，这是第一版的简化。
  """
  spec = get_spec()
  for geom in spec.geoms:
    if geom.group == 0:
      geom.group = 3
  return spec


def lidar_loco_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = xgb_rough_env_cfg(play=play)
  cfg.scene.entities["robot"].spec_fn = _robot_spec

  base = ObjRef(type="body", name=BASE_BODY, entity="robot")
  cfg.scene.sensors += (
    LidarSensorCfg(name="lidar", frame=base),
    # 只给 critic。原有的 terrain_scan 保留给 upright 奖励估计地形法向。
    RayCastSensorCfg(
      name="terrain_scan_top",
      frame=base,
      ray_alignment="yaw",
      pattern=loco_mdp.RaisedGridPatternCfg(size=(1.6, 1.0), resolution=0.1),
      max_distance=5.0 + loco_mdp.RAISE,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    ),
  )

  # 原配置的 sub_terrains 与 mjlab 全局预设共用同一个字典，先复制再加，以免影响旧任务。
  gen = cfg.scene.terrain.terrain_generator
  total = sum(t.proportion for t in gen.sub_terrains.values())
  gen.sub_terrains = {name: replace(t) for name, t in gen.sub_terrains.items()}
  # 新地形占全部的 20% [自定]，其余地形之间的比例不变。
  gen.sub_terrains[OBSTACLES] = SparseObstaclesTerrainCfg(proportion=total * 0.25)

  actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
  proprio = ("base_ang_vel", "projected_gravity", "command")
  proprio += ("joint_pos", "joint_vel", "actions")
  height_scan = ObservationTermCfg(
    func=envs_mdp.height_scan,
    params={"sensor_name": "terrain_scan_top"},
    scale=HEIGHT_SCALE,
  )
  cfg.observations = {
    # 每帧 45 维，噪声沿用 [现有]。形状 [B, 6, 45]，最后一帧为当前帧。
    "deploy_proprio": ObservationGroupCfg(
      terms={name: actor[name] for name in proprio},
      enable_corruption=not play,
      history_length=HISTORY,
      flatten_history_dim=False,
    ),
    # 高度 187 + 是否看到过 187。误差已在 Perception 中加入，不再叠加均匀噪声。
    "deploy_map": ObservationGroupCfg(
      terms={
        "heights": ObservationTermCfg(
          func=loco_mdp.lidar_heights,
          params={"perception": PerceptionCfg(map_errors=not play)},
          scale=HEIGHT_SCALE,
        ),
        "seen": ObservationTermCfg(func=loco_mdp.lidar_seen),
      },
    ),
    # 沿用 [现有] 的 259 维 critic 输入，全部为无噪声真值。
    "privileged": ObservationGroupCfg(terms={**critic, "height_scan": height_scan}),
    # 速度估计器的训练标签。
    "privileged_velocity": ObservationGroupCfg(
      terms={
        "base_lin_vel": ObservationTermCfg(
          func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
        )
      },
    ),
  }

  if not play:
    cfg.curriculum["truth_pose_ratio"] = CurriculumTermCfg(
      func=loco_mdp.truth_pose_ratio,
      # 轮数 [自定]，方案 5.4 节。旧版约 1700 轮才学会走、3000 轮地形等级才稳定，故从 3000 轮起撤。
      params={
        "start_iter": 3000,
        "end_iter": 5000,
        "steps_per_iter": NUM_STEPS_PER_ENV,
      },
    )
    cfg.curriculum[OBSTACLES] = CurriculumTermCfg(
      func=loco_mdp.terrain_type_stats, params={"terrain_name": OBSTACLES}
    )
  return cfg
