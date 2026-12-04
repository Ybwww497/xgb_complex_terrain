"""Static checks: compile the mjlab-configured XGB and inspect standing pose."""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mjlab.entity.entity import Entity  # noqa: E402

from xgb_ct.xgb_constants import get_xgb_robot_cfg  # noqa: E402

spec = Entity(get_xgb_robot_cfg()).spec
floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(5, 5, 0.1))
floor.name = "floor"
m = spec.compile()
d = mujoco.MjData(m)
print("total mass", round(float(m.body_subtreemass[1]), 3))
joints = [m.joint(i).name for i in range(1, m.njnt)]
print("joints", joints)
print("actuators", [m.actuator(i).name for i in range(m.nu)])
print("kp", m.actuator_gainprm[:, 0].round(3).tolist())
print("kd", (-m.actuator_biasprm[:, 2]).round(3).tolist())
print("forcerange", m.actuator_forcerange[0].tolist())
print("armature", m.dof_armature[6:9].tolist(), "frictionloss", m.dof_frictionloss[6:9].tolist())
for i in range(m.ngeom):
  g = m.geom(i)
  if g.contype[0] or g.conaffinity[0]:
    print(f"  geom {g.name:22s} condim={g.condim[0]} friction={g.friction.round(4).tolist()}")

default = np.array([0.0, 0.8, -1.5] * 4)
d.qpos[:3] = (0, 0, 1.0)
d.qpos[3:7] = (1, 0, 0, 0)
d.qpos[7:] = default
mujoco.mj_forward(m, d)
feet = [m.site(n).id for n in ("FR", "FL", "RR", "RL")]
print("foot z at base z=1.0:", (d.site_xpos[feet, 2] - 1.0).round(4).tolist())
print("standing base height ~", round(1.0 - d.site_xpos[feet, 2].mean() + 0.03, 4))
print("self contacts at default pose (base in the air):", d.ncon)
for c in d.contact[: d.ncon]:
  print("   ", m.geom(c.geom1).name, "<->", m.geom(c.geom2).name, round(c.dist, 4))

# Drop test with PD holding the default pose for 2 s.
d.qpos[:3] = (0, 0, 0.34)
d.ctrl[:] = default
for _ in range(int(2.0 / m.opt.timestep)):
  mujoco.mj_step(m, d)
print("after 2s hold: base z", round(float(d.qpos[2]), 4), "ncon", d.ncon)
print("contacts:", sorted({m.geom(c.geom1).name + "|" + m.geom(c.geom2).name for c in d.contact[: d.ncon]}))
