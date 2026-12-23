"""阶段 1 验收：俯仰角对比、建图误差、覆盖率、箱子发现率，并出图（方案 5.1、5.6 节）。

让旧运控 model_9999（真值观测）带着雷达走，定位用真值，单独考察雷达和建图。
用法：python locomotion_controller/checks/check_mapping.py [--pitch 10 20 30] [--rays 400]
"""

import argparse
import json
from pathlib import Path

import _common as c
import mujoco
import numpy as np
import torch

SCENES = {
  "flat_boxes": "sparse_obstacles",
  "stairs_up": "pyramid_stairs_inv",  # 出生在坑底，向外走为上台阶
  "stairs_down": "pyramid_stairs",  # 出生在顶部，向外走为下台阶
}
MOTIONS = {
  "前进0.5": (0.5, 0.0, 0.0),
  "前进1.0": (1.0, 0.0, 0.0),
  "后退0.5": (-0.5, 0.0, 0.0),
  "侧移0.5": (0.0, 0.5, 0.0),
  "转弯0.7": (0.0, 0.0, 0.7),
}
WALK, TURN_TIME, TIME_LIMIT = 2.0, 3.0, 8.0  # 走满 2 m 或转满 3 s 时统计；最多走 8 s


def true_map(env, i: int) -> np.ndarray:
  """独立于被测代码：用 MuJoCo 从高处逐点向下打射线，得到 8×8 m 真值高度 [80, 80]。"""
  model, data = env.sim.mj_model, mujoco.MjData(env.sim.mj_model)
  mujoco.mj_forward(model, data)
  robot = env.scene["robot"].data
  x0, y0, z0 = robot.root_link_pos_w[i].tolist()
  yaw = float(robot.heading_w[i])
  axis = 4.0 - 0.1 * (np.arange(80) + 0.5)
  group, geom = np.array([1, 0, 0, 0, 0, 0], np.uint8), np.zeros(1, np.int32)
  out = np.full((80, 80), np.nan)
  for a, x in enumerate(axis):
    for b, y in enumerate(axis):
      px = x0 + np.cos(yaw) * x - np.sin(yaw) * y
      py = y0 + np.sin(yaw) * x + np.cos(yaw) * y
      d = mujoco.mj_ray(
        model, data, np.array([px, py, z0 + 5]), np.array([0, 0, -1.0]), group, 1, -1, geom
      )
      if d >= 0:
        out[a, b] = z0 + 5 - d
  return out


def boxes_found(env, mask: torch.Tensor) -> dict[str, list[int]]:
  """4 m 内的箱子有多少已出现在地图上（箱子范围内有格子比脚下高 0.3 m 以上）。"""
  model, p = env.sim.mj_model, env.perception
  robot = env.scene["robot"].data
  ids = [g for g in range(model.ngeom) if np.allclose(model.geom_size[g][:2], 0.25)]
  boxes = torch.tensor(model.geom_pos[ids][:, :2], device=env.device).float()
  axis = torch.linspace(-0.15, 0.15, 4, device=env.device)  # 旋转后仍在箱子内
  offsets = torch.cartesian_prod(axis, axis)
  points = (boxes.unsqueeze(1) + offsets).view(1, -1, 2) - p._start_pos[:, None, :2]
  cos, sin = p._start_yaw.cos().unsqueeze(-1), p._start_yaw.sin().unsqueeze(-1)
  x, y = points[..., 0], points[..., 1]
  height, seen = p.map.lookup(torch.stack([cos * x + sin * y, cos * y - sin * x], -1))
  ground = (p.loc.pos[:, 2] - p.drop).unsqueeze(-1)
  found = (seen & (height - ground > 0.3)).view(len(mask), len(ids), -1).any(-1)
  rel = boxes - robot.root_link_pos_w[:, None, :2]
  angle = torch.atan2(rel[..., 1], rel[..., 0]) - robot.heading_w.unsqueeze(-1)
  angle = torch.atan2(angle.sin(), angle.cos()).abs()
  near = (rel.norm(dim=-1) < 4.0) & mask.unsqueeze(-1)
  front, back = angle < np.pi / 4, angle > 3 * np.pi / 4
  sectors = {"前方": near & front, "侧面": near & ~front & ~back}
  return {k: [int((found & m).sum()), int(m.sum())] for k, m in sectors.items()}


def snapshot(env, i: int) -> dict[str, np.ndarray]:
  """第 i 只狗的点云、雷达高度图和真值高度图。"""
  p = env.perception
  nav = p.navigation_map()[i].cpu().numpy()
  foot = float(env.scene["robot"].data.root_link_pos_w[i, 2] - p.drop[i])
  truth = np.clip(true_map(env, i) - foot, -1, 1)
  cloud = []
  for _ in range(p.lidar.cfg.pattern.sweeps):  # 原地扫满一帧
    env.sim.sense()
    points, valid = p.lidar.points_b(p.cfg.range_noise, p.cfg.point_dropout)
    cloud.append(points[i][valid[i]].cpu().numpy())
  p._last_scan = p.lidar.scan_id  # 这一帧只用于画图，不写入地图
  return {
    "height": np.where(nav[1] > 0, nav[0], np.nan),
    "truth": truth.reshape(40, 2, 40, 2).max(axis=(1, 3)),
    "points": np.concatenate(cloud),
  }


def draw(picture: dict[str, np.ndarray], path: Path, title: str) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
  pts, height, truth = picture["points"], picture["height"], picture["truth"]
  dot = axes[0].scatter(-pts[:, 1], pts[:, 0], c=pts[:, 2], s=3)
  axes[0].set(xlim=(-4, 4), ylim=(-4, 4), aspect="equal", title="point cloud, 1 frame")
  fig.colorbar(dot, ax=axes[0])
  low = np.nanmin(truth)
  scale = {"vmin": low, "vmax": max(np.nanmax(truth), low + 0.1)}
  diff = {"vmin": -0.2, "vmax": 0.2, "cmap": "RdBu_r"}
  for ax, name, image, style in (
    (axes[1], "lidar height map", height, scale),
    (axes[2], "true height map", truth, scale),
    (axes[3], "error (lidar - true)", height - truth, diff),
  ):
    ax.set_facecolor("0.75")
    fig.colorbar(ax.imshow(image, extent=(-4, 4, -4, 4), **style), ax=ax)
    ax.plot(0, 0, "r^")
    ax.set_title(name)
  fig.suptitle(f"{title}   (robot at centre, forward is up; metres; grey = never seen)")
  fig.tight_layout()
  fig.savefig(path, dpi=100)
  plt.close(fig)


@torch.no_grad()
def run(env, policy: c.OldPolicy, pitch: float):
  """每种动作分给一组狗同时走，各自达到统计条件时记录一次。"""
  p, robot, dt = env.perception, env.scene["robot"].data, env.step_dt
  env.scene["lidar"].cfg.pattern.pitch_deg = pitch
  p.truth_ratio = 1.0
  obs, _ = env.reset(seed=1)
  names, n = list(MOTIONS), env.num_envs
  group = torch.arange(n, device=env.device) * len(names) // n
  command = torch.tensor(list(MOTIONS.values()), device=env.device)[group]
  start = robot.root_link_pos_w[:, :2].clone()
  done = torch.zeros(n, dtype=torch.bool, device=env.device)
  fell = done.clone()
  coverage = torch.zeros(n, device=env.device)
  errors, picture = [], None
  # 拍难度最高的那只前进的狗。
  levels = env.scene.terrain.terrain_levels
  target = int(torch.where(group == 0, levels, -1).argmax())
  boxes = {name: {"前方": [0, 0], "侧面": [0, 0]} for name in names}
  has_boxes = SCENES["flat_boxes"] in env.scene.terrain.cfg.terrain_generator.sub_terrains
  for step in range(round(TIME_LIMIT / dt)):
    c.set_command(env, command)
    proprio = obs["deploy_proprio"][:, -1].clone()
    proprio[:, 6:9] = command
    heights = c.truth_heights(env, "terrain_scan")
    obs, _, terminated, _, _ = env.step(
      policy(proprio, robot.root_link_lin_vel_b, heights)
    )
    fell |= terminated & ~done
    walked = (robot.root_link_pos_w[:, :2] - start).norm(dim=-1) >= WALK
    turning = group == names.index("转弯0.7")
    ready = torch.where(turning, (step + 1) * dt >= TURN_TIME, walked)
    new = ready & ~done & ~fell
    done |= new
    if new.any():
      coverage[new] = p.seen[new].float().mean(dim=1)
      error = (p.heights - c.truth_heights(env, "terrain_scan_top")).abs()
      errors.append(error[p.seen & new.unsqueeze(-1)])
      if has_boxes:
        for g in group[new].unique().tolist():
          for sector, (a, b) in boxes_found(env, new & (group == g)).items():
            boxes[names[g]][sector][0] += a
            boxes[names[g]][sector][1] += b
    if new[target]:
      picture = snapshot(env, target)
    if (done | fell).all():
      break
  report: dict = {}
  for g, name in enumerate(names):
    ok = (group == g) & done
    row = {"完成": int(ok.sum()), "摔倒": int((fell & (group == g)).sum())}
    if ok.any():
      row["覆盖率"] = round(coverage[ok].mean().item(), 3)
    row |= {f"{k}箱子": f"{a}/{b}" for k, (a, b) in boxes[name].items() if b}
    report[name] = row
  error = torch.cat(errors)
  report["高度误差m"] = {
    "中位数": round(error.median().item(), 4),
    "90%分位": round(error.sort().values[int(0.9 * len(error))].item(), 4),
  }
  return report, picture


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--pitch", type=float, nargs="+", default=[10.0, 20.0, 30.0])
  parser.add_argument("--rays", type=int, nargs="+", default=[400], help="每控制步射线数")
  parser.add_argument("--scenes", nargs="+", choices=list(SCENES), default=list(SCENES))
  parser.add_argument("--num-envs", type=int, default=100)
  parser.add_argument("--out", type=Path, default=c.ROOT / "logs/mapping_check")
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  policy = c.OldPolicy()
  for scene in args.scenes:
    for rays in args.rays:
      env = c.make_env([SCENES[scene]], args.num_envs, rows=5, rays_per_step=rays)
      for pitch in args.pitch:
        name = f"{scene}_pitch{pitch:.0f}_rays{rays}"
        report, picture = run(env, policy, pitch)
        (args.out / f"{name}.json").write_text(
          json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"\n[{name}]")
        for key, row in report.items():
          print(f"  {key}: {row}")
        if picture is not None:
          draw(picture, args.out / f"{name}.png", name)
      env.close()
  print(f"\n结果和图片在 {args.out}")


if __name__ == "__main__":
  main()
