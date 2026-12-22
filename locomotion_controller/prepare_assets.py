"""Copy the released MATRiX XGB model into xgb_ct/assets for mjlab.

The source file is never modified. Changes made to the copy:
- name collision geoms (mjlab collision config matches by name),
- add per-foot sites FR/FL/RR/RL (used by foot height/slip rewards),
- add imu_ang_vel / imu_lin_vel / root_angmom sensors (mjlab obs),
- drop torque motors, keyframe and bridge sensors (mjlab adds its own).
Mass, inertia, joint ranges, frictionloss and geometry are unchanged.
"""

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "UeSim/Content/model/xgb"
OUT = HERE / "xgb_ct/assets"
LEGS = {"FAR": "FR", "FBL": "FL", "RAR": "RR", "RBL": "RL"}
FOOT_Z = "0 0 -0.21366"


def is_visual(geom: ET.Element) -> bool:
  return geom.get("contype") == "0" and geom.get("conaffinity") == "0"


def main() -> None:
  if (OUT / "manifest.json").exists():
    raise SystemExit(f"{OUT} already prepared; delete it to regenerate.")
  (OUT / "meshes").mkdir(parents=True, exist_ok=True)
  tree = ET.parse(SOURCE / "xgb.xml")
  root = tree.getroot()
  root.find("compiler").set("meshdir", "meshes")
  for mesh in root.findall("asset/mesh"):
    shutil.copy2(SOURCE / "assets" / mesh.get("file"), OUT / "meshes")

  for body in root.iter("body"):
    name = body.get("name")
    collisions = [g for g in body.findall("geom") if not is_visual(g)]
    for geom in body.findall("geom"):
      if is_visual(geom):
        geom.set("group", "1")
    if name == "base_link":
      collisions[0].set("name", "base_collision")
    elif name.endswith("_HIP_LINK"):
      collisions[0].set("name", f"{name[:3]}_HIP_collision")
    elif name.endswith("_KNEE_LINK"):
      shank, foot = collisions
      shank.set("name", f"{name[:3]}_KNEE_collision")
      foot.set("name", f"{LEGS[name[:3]]}_foot_collision")
      ET.SubElement(
        body, "site", name=LEGS[name[:3]], pos=FOOT_Z, size="0.03", group="5"
      )

  for tag in ("actuator", "keyframe", "sensor"):
    node = root.find(tag)
    if node is not None:
      root.remove(node)
  sensor = ET.SubElement(root, "sensor")
  ET.SubElement(sensor, "gyro", name="imu_ang_vel", site="imu")
  ET.SubElement(sensor, "velocimeter", name="imu_lin_vel", site="imu")
  ET.SubElement(sensor, "subtreeangmom", name="root_angmom", body="base_link")
  ET.indent(tree, space="  ")
  tree.write(OUT / "xgb.xml", encoding="unicode")

  sha = {
    str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(OUT.rglob("*"))
    if p.is_file()
  }
  source_sha = hashlib.sha256((SOURCE / "xgb.xml").read_bytes()).hexdigest()
  manifest = {"source": str(SOURCE / "xgb.xml"), "source_sha256": source_sha}
  manifest["files"] = sha
  (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print(f"Wrote {len(sha)} files to {OUT}")


if __name__ == "__main__":
  main()
