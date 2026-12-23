"""阶段 2 验收：A / B / C 三种情况在同一批场景中对比（方案 6.5 节）。

  A 旧 model_9999：真值地图，真值线速度
  B 旧 model_9999：雷达图，新估计器的线速度
  C 新运控：雷达图，自带估计器
用法：python locomotion_controller/evaluate.py <新运控 model_*.pt> [--episodes 500]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "checks"))

import _common as c  # noqa: E402
import torch  # noqa: E402

from export_policy import load_actor  # noqa: E402

LEVELS = 10  # 每种地形的难度级数；台阶第 9 级为 0.1 m
# 场景：（指令类型，时长 s）。每局都从空图开始；"开局空图"第一步就朝随机方向走，只看前 3 s。
SCENES = {
  "前进": ("forward", 8.0),
  "后退": ("backward", 8.0),
  "侧移": ("lateral", 8.0),
  "开局空图": ("random", 3.0),
}
CASES = ("A", "B", "C")


def make_commands(kind: str, n: int, device: str) -> torch.Tensor:
  """用固定种子生成，三种情况的指令完全相同。"""
  gen = torch.Generator().manual_seed(0)
  speed = 0.5 + 0.5 * torch.rand(n, generator=gen)  # 0.5 ~ 1.0 m/s [自定]
  sign = torch.randint(0, 2, (n,), generator=gen) * 2.0 - 1.0
  angle = torch.rand(n, generator=gen) * 2.0 * torch.pi
  zero = torch.zeros(n)
  vx, vy = {
    "forward": (speed, zero),
    "backward": (-speed, zero),
    "lateral": (zero, speed * sign),
    "random": (speed * angle.cos(), speed * angle.sin()),
  }[kind]
  return torch.stack([vx, vy, zero], dim=-1).to(device)


@torch.no_grad()
def rollout(env, case, old, actor, kind, seconds, blackout=False) -> dict:
  p, robot, n = env.perception, env.scene["robot"].data, env.num_envs
  p.truth_ratio, p.force_blackout = 0.0, blackout  # 全部使用速度推算
  terrain = env.scene.terrain
  terrain.terrain_levels[:] = torch.arange(n, device=env.device) % LEVELS
  origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
  terrain.env_origins[:] = origins
  obs, _ = env.reset(seed=0)
  command = make_commands(kind, n, env.device)
  start = robot.root_link_pos_w[:, :2].clone()
  alive = torch.ones(n, dtype=torch.bool, device=env.device)
  fell = ~alive
  steps = torch.zeros(n, device=env.device)
  track, est_sq, moved = steps.clone(), steps.clone(), steps.clone()
  for _ in range(round(seconds / env.step_dt)):
    c.set_command(env, command)
    obs["deploy_proprio"][:, -1, 6:9] = command
    velocity = robot.root_link_lin_vel_b.clone()
    estimate = actor.estimate_velocity(obs)
    p.set_velocity(estimate)
    proprio = obs["deploy_proprio"][:, -1]
    if case == "A":
      action = old(proprio, velocity, c.truth_heights(env, "terrain_scan"))
    elif case == "B":
      action = old(proprio, estimate, p.heights)
    else:
      action = actor(obs)
    track += (command[:, :2] - velocity[:, :2]).norm(dim=-1) * alive
    est_sq += (estimate - velocity)[:, :2].square().sum(-1) * alive
    distance = (robot.root_link_pos_w[:, :2] - start).norm(dim=-1)
    moved = torch.where(alive, distance, moved)
    steps += alive
    obs, _, terminated, truncated, _ = env.step(action)
    # 走出地形边界（truncated）不算摔倒，但这一局到此为止。
    fell |= terminated & alive
    alive &= ~(terminated | truncated)
  p.force_blackout = False
  result = {
    "局数": n,
    "摔倒率": fell.float().mean().item(),
    "速度误差": (track / steps).mean().item(),
  }
  if case != "A":
    result["线速度估计RMSE"] = (est_sq.sum() / steps.sum()).sqrt().item()
  # 通过：没摔倒，且走出 2.5 m（离开 1.5 m 的平台并跨过至少 3 级台阶）。[自定]
  passed = (~fell & (moved > 2.5)).float()
  levels = terrain.terrain_levels
  result["各级通过率"] = [passed[levels == k].mean().item() for k in range(LEVELS)]
  return result


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--episodes", type=int, default=500, help="每种地形每个场景的局数")
  parser.add_argument("--terrains", nargs="+", default=c.terrain_names())
  parser.add_argument("--scenes", nargs="+", choices=list(SCENES), default=list(SCENES))
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()
  out = args.out or args.checkpoint.parent / f"eval_{args.checkpoint.stem}.json"

  old, actor = c.OldPolicy(), load_actor(args.checkpoint, c.DEVICE)
  results: dict = {}
  for terrain in args.terrains:
    env = c.make_env([terrain], args.episodes, rows=LEVELS)
    results[terrain] = {}
    for scene in args.scenes:
      kind, seconds = SCENES[scene]
      results[terrain][scene] = {
        case: rollout(env, case, old, actor, kind, seconds) for case in CASES
      }
    if terrain == "flat":
      results[terrain]["整图失效"] = {
        "C": rollout(env, "C", old, actor, "forward", 8.0, blackout=True)
      }
    env.close()
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")

  print("\n| 地形 | 场景 | 情况 | 局数 | 摔倒率 | 速度误差 m/s | 线速度估计 RMSE m/s |")
  print("|---|---|---|---|---|---|---|")
  for terrain, scenes in results.items():
    for scene, cases in scenes.items():
      for case, r in cases.items():
        rmse = r.get("线速度估计RMSE")
        rmse = "真值" if rmse is None else f"{rmse:.3f}"
        print(
          f"| {terrain} | {scene} | {case} | {r['局数']} | {r['摔倒率']:.1%}"
          f" | {r['速度误差']:.3f} | {rmse} |"
        )
  for terrain, label in (("pyramid_stairs_inv", "上"), ("pyramid_stairs", "下")):
    for case, r in results.get(terrain, {}).get("前进", {}).items():
      rates = r["各级通过率"]
      ok = [k for k in range(LEVELS) if rates[k] >= 0.9]
      top = f"{max(ok) / (LEVELS - 1) * 0.1:.3f} m" if ok else "无"
      print(f"{label}台阶 {case}：0.1 m 通过率 {rates[-1]:.0%}；通过率 ≥ 90% 的最高单级 {top}")
  print(f"详细结果：{out}")


if __name__ == "__main__":
  main()
