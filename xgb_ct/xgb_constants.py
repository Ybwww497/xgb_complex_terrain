# 机器人：模型、PD、力矩、默认姿势
"""MATRiX XGB constants, structured like mjlab's go1_constants.py.

Control parameters come from the official motion-control config
MATRiX_Robot_MC-v0.6.6/config/xg/xg-user-parameters.yaml (FSM_RL_*):
kp=20, kd=0.7 for all joints; action scale 0.25 as in the RL deploy.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

XGB_XML: Path = Path(__file__).resolve().parent / "assets" / "xgb.xml"


def get_spec() -> mujoco.MjSpec:
  if not XGB_XML.exists():
    raise FileNotFoundError(f"{XGB_XML} missing; run prepare_assets.py first.")
  return mujoco.MjSpec.from_file(str(XGB_XML))


# One actuator group over all joints keeps the XML joint order
# FAR, FBL, RAR, RBL x (ABAD, HIP, KNEE), matching the MATRiX contract.
XGB_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_JOINT",),
  stiffness=20.0,
  damping=0.7,
  effort_limit=28.0,
  # armature / frictionloss: None keeps the released XML values
  # (armature 0, frictionloss 0.2), same as the MATRiX simulator.
)

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.34),
  joint_pos={".*_ABAD_JOINT": 0.0, ".*_HIP_JOINT": 0.8, ".*_KNEE_JOINT": -1.5},
  joint_vel={".*": 0.0},
)

FOOT_GEOMS = ("FR_foot_collision", "FL_foot_collision",
              "RR_foot_collision", "RL_foot_collision")
FOOT_SITES = ("FR", "FL", "RR", "RL")
BASE_BODY = "base_link"
_foot_regex = "^[FR][LR]_foot_collision$"
_collision_regex = r".*_collision"

# Same as Go1 FULL_COLLISION: feet condim 6 with custom friction,
# all other colliders frictionless (condim 1).
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(_collision_regex,),
  contype=1,
  conaffinity=1,
  solref=(0.01, 1),
  condim={_foot_regex: 6, _collision_regex: 1},
  priority={_foot_regex: 1, ".*": 0},
  friction={_foot_regex: (1, 5e-3, 5e-4)},
)

XGB_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(XGB_ACTUATOR_CFG,),
  soft_joint_pos_limit_factor=0.9,
)

XGB_ACTION_SCALE = 0.25


def get_xgb_robot_cfg() -> EntityCfg:
  """Return a fresh XGB EntityCfg (new instance each call)."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=XGB_ARTICULATION,
  )
