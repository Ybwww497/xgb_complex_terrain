# 任务：在mjlab默认配置上改名字、加地形项
"""MATRiX XGB rough-terrain velocity env with height scan.

Robot is XGB (xgb_constants.py). The terrain-related settings are mjlab's
own rough-terrain defaults (the ones the XGB flat run removed): terrain
generator ROUGH_TERRAINS_CFG with level curriculum, terrain_scan height map
in actor and critic observations, ground/self collision penalties,
thigh-contact termination, out-of-bounds termination, terrain-aware upright.
Everything else matches the XGB flat run (xgb_flat_cc).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .xgb_constants import (
  BASE_BODY,
  FOOT_GEOMS,
  FOOT_SITES,
  XGB_ACTION_SCALE,
  get_xgb_robot_cfg,
)

LEGS = ("FAR", "FBL", "RAR", "RBL")
THIGH_GEOMS = tuple(f"{leg}_HIP_collision" for leg in LEGS)
SHANK_GEOMS = tuple(f"{leg}_KNEE_collision" for leg in LEGS)
TRUNK_GEOMS = ("base_collision",)


def _friction_event(axis: int, ranges, log: bool) -> EventTermCfg:
  params = {
    "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOMS),
    "operation": "abs",
    "axes": [axis],
    "ranges": ranges,
    "shared_random": True,
  }
  if log:
    params["distribution"] = "log_uniform"
  return EventTermCfg(mode="startup", func=envs_mdp.dr.geom_friction, params=params)


def _ground_touch(name: str, geoms: tuple[str, ...]) -> ContactSensorCfg:
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(mode="geom", entity="robot", pattern=geoms),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )


def xgb_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """XGB rough terrain velocity configuration (actor sees height scan)."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.contact_sensor_maxmatch = 500

  cfg.scene.entities = {"robot": get_xgb_robot_cfg()}

  # Height map rays from the XGB base; foot height scan on XGB foot sites.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = BASE_BODY
    elif sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=BASE_BODY, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=BASE_BODY, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  thigh_ground_cfg = _ground_touch("thigh_ground_touch", THIGH_GEOMS)
  shank_ground_cfg = _ground_touch("shank_ground_touch", SHANK_GEOMS)
  trunk_ground_cfg = _ground_touch("trunk_ground_touch", TRUNK_GEOMS)
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
    thigh_ground_cfg,
    shank_ground_cfg,
    trunk_ground_cfg,
  )

  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.terrain_generator is not None
  cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = XGB_ACTION_SCALE

  cfg.viewer.body_name = BASE_BODY
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  # Per-axis foot friction randomization for condim 6.
  del cfg.events["foot_friction"]
  cfg.events["foot_friction_slide"] = _friction_event(0, (0.3, 1.5), False)
  cfg.events["foot_friction_spin"] = _friction_event(1, (1e-4, 2e-2), True)
  cfg.events["foot_friction_roll"] = _friction_event(2, (1e-5, 5e-3), True)
  cfg.events["base_com"].params["asset_cfg"].body_names = (BASE_BODY,)

  standing = {r".*_(ABAD|HIP)_JOINT": 0.05, r".*_KNEE_JOINT": 0.1}
  moving = {r".*_(ABAD|HIP)_JOINT": 0.3, r".*_KNEE_JOINT": 0.6}
  cfg.rewards["pose"].params["std_standing"] = standing
  cfg.rewards["pose"].params["std_walking"] = dict(moving)
  cfg.rewards["pose"].params["std_running"] = dict(moving)

  cfg.rewards["upright"].params["asset_cfg"].body_names = (BASE_BODY,)
  cfg.rewards["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (BASE_BODY,)
  for reward_name in ("foot_clearance", "foot_slip"):
    cfg.rewards[reward_name].params["asset_cfg"].site_names = FOOT_SITES
  cfg.rewards["body_ang_vel"].weight = 0.0
  cfg.rewards["angular_momentum"].weight = 0.0
  cfg.rewards["air_time"].weight = 0.0

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name},
  )
  cfg.rewards["shank_collision"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": shank_ground_cfg.name},
  )
  cfg.rewards["trunk_head_collision"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": trunk_ground_cfg.name},
  )

  # On rough terrain the body tilts a lot; no orientation termination.
  # Thigh-ground contact means fallen; out_of_terrain_bounds stays.
  cfg.terminations.pop("fell_over", None)
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": thigh_ground_cfg.name},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    gen = cfg.scene.terrain.terrain_generator
    gen.curriculum = False
    gen.num_cols = 5
    gen.num_rows = 5
    gen.border_width = 10.0

  return cfg
