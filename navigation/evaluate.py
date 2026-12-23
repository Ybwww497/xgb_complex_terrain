"""导航验收：四种方法在同一批没见过的房间里对比（方案 8.9 节）。

  1 直线奔向终点        最低基线
  2 RL，关闭安全层      网络仍是带安全层训练的，不是严格的消融实验
  3 RL + 安全层         本方案
  4 同 3，但地图和定位用真值   看感知误差造成多少损失，不是部署方案；不限制后退
用法：python navigation/evaluate.py <导航 model_*.pt> --loco <运控 model_*.pt>
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import navigation  # noqa: E402,F401  设置导入路径

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from navigation.env.env_cfg import nav_env_cfg  # noqa: E402
from navigation.env.rooms import CELLS, CLEARANCE, RES, SIZE, far_from  # noqa: E402

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
TIERS = {"低": range(0, 3), "中": range(3, 7), "高": range(7, 10)}  # 难度级 [自定]
SEED = 1000  # 训练用 42，这里的房间都没见过
OUTCOMES = {
  "success": "成功",
  "hard_collision": "碰撞",
  "fell_over": "摔倒",
  "standing_still": "不动",
  "time_out": "超时",
}
DIRECTIONS = ("前", "侧", "后")  # 以 60°、120° 为界
GROUNDS = {"flat": "平地", "stairs": "台阶", "slope": "斜坡", "rough": "起伏"}

Policy = Callable[[TensorDict], torch.Tensor]


def make_env(
  loco: str, levels: list[int], columns: list[int], pairs: list[int], **kwargs
) -> ManagerBasedRlEnv:
  """第 i 个环境固定在（levels[i], columns[i]）房间，使用第 pairs[i] 对起点终点。"""
  cfg = nav_env_cfg(loco)
  cfg.seed = cfg.scene.terrain.terrain_generator.seed = SEED
  cfg.scene.num_envs = len(levels)
  cfg.curriculum = {}
  env = ManagerBasedRlEnv(cfg, device=DEVICE, **kwargs)
  terrain = env.scene.terrain
  terrain.terrain_levels[:] = torch.tensor(levels, device=DEVICE)
  terrain.terrain_types[:] = torch.tensor(columns, device=DEVICE)
  env.nav.fixed_pair = torch.tensor(pairs, device=DEVICE)
  return env


def go_straight(obs: TensorDict) -> torch.Tensor:
  """方法 1：转向终点并前进，不看地图。增益为 [自定]。"""
  goal = obs["nav_state"][:, -2:]  # 最新一帧的终点相对位置
  bearing = torch.atan2(goal[:, 1], goal[:, 0])
  speed = goal.norm(dim=-1).clamp(max=1.0) * bearing.cos().clamp(min=0.0)
  return torch.stack([speed, torch.zeros_like(speed), 2.0 * bearing], dim=-1)


def with_truth(policy: Policy) -> Policy:
  """方法 4：把导航观测换成 critic 用的真值版。射线也换成真值。"""

  def act(obs: TensorDict) -> torch.Tensor:
    obs = obs.clone(recurse=False)
    obs["nav_map"], obs["nav_state"] = obs["true_map"], obs["true_state"]
    obs["nav_rays"] = obs["true_rays"]
    return policy(obs)

  return act


@torch.no_grad()
def rollout(
  env: ManagerBasedRlEnv,
  policy: Policy,
  max_steps: int = 610,
  limit_reverse: bool = True,
) -> dict:
  """每个环境只记录第一局。"""
  torch.manual_seed(SEED)
  obs, _ = env.reset()
  nav, p, n = env.nav, env.perception, env.num_envs
  data = nav.robot.data
  term = env.action_manager.get_term("velocity")
  term.limit_reverse[:] = limit_reverse
  limited = torch.zeros(n, device=DEVICE)
  side = np.full(n, "", dtype=object)  # 第一次碰到障碍（机身或腿）时，它在哪个方向
  running = torch.ones(n, dtype=torch.bool, device=DEVICE)
  outcome = np.full(n, "time_out", dtype=object)
  steps, length, drift = (torch.zeros(n, device=DEVICE) for _ in range(3))
  touched = torch.zeros(n, dtype=torch.bool, device=DEVICE)
  xy = data.root_link_pos_w[:, :2].clone()
  start, goal = xy.cpu().numpy(), nav.goal_w[:, :2].cpu().numpy()
  tracks = [start]
  for _ in range(max_steps):
    drift = torch.where(running, (p.loc.pos - p.true_pose()[0])[:, :2].norm(dim=-1), drift)
    batch = TensorDict(obs, batch_size=[n])
    batch["true_rays"] = nav.local_view()[1]
    obs, _, terminated, truncated, _ = env.step(policy(batch))
    done = (terminated | truncated) & running
    for name in OUTCOMES:
      outcome[(env.termination_manager.get_term(name) & done).cpu().numpy()] = name
    touch = touching(env) & running
    first = (touch & ~touched).cpu().numpy()
    touched |= touch
    angle = nav.grid.angles[nav.rays.argmin(dim=-1)]
    sector = (angle.cos() < 0.5).long() + (angle.cos() < -0.5).long()
    side[first] = np.array(DIRECTIONS, dtype=object)[sector.cpu().numpy()[first]]
    limited += term.reverse_limited & running
    steps += running
    running &= ~done
    # 结束的环境已被重置，位置不再有意义。
    new = torch.where(running.unsqueeze(-1), data.root_link_pos_w[:, :2], xy)
    length += (new - xy).norm(dim=-1)
    xy = new.clone()
    tracks.append(xy.cpu().numpy())
    if not running.any():
      break
  return {
    "outcome": outcome,
    "seconds": (steps * env.step_dt).cpu().numpy(),
    "length": length.cpu().numpy(),
    "drift": drift.cpu().numpy(),
    "touched": touched.cpu().numpy(),
    "limited": (limited / steps).cpu().numpy(),
    "side": side,
    "tracks": np.stack(tracks, axis=1),
    "start": start,
    "goal": goal,
  }


def touching(env: ManagerBasedRlEnv) -> torch.Tensor:
  """本步内机身或腿是否碰到过障碍，即 collision 惩罚是否生效。"""
  index = env.reward_manager.active_terms.index("collision")
  return env.reward_manager._step_reward[:, index] < 0


def room_cells(env: ManagerBasedRlEnv, level: int, column: int, name: str) -> np.ndarray:
  z = env.scene.terrain.flat_patches[name][level, column, :, 2]
  return z.view(CELLS, CELLS).cpu().numpy()


def shortest_paths(env: ManagerBasedRlEnv) -> np.ndarray:
  """每个环境从起点到终点、沿 ≥ 1.0 m 宽通道的最短路长，m。用于 SPL。"""
  terrain, result = env.scene.terrain, []
  index = np.arange(CELLS**2).reshape(CELLS, CELLS)
  for level, column, pair in zip(
    terrain.terrain_levels.tolist(),
    terrain.terrain_types.tolist(),
    env.nav.fixed_pair.tolist(),
    strict=True,
  ):
    top, ground = (room_cells(env, level, column, k) for k in ("top", "ground"))
    free = far_from(top - ground > 0.3, CLEARANCE)
    rows, cols, costs = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):
      a = np.s_[: CELLS - di, max(0, -dj) : CELLS - max(0, dj)]
      b = np.s_[di:, max(0, dj) : CELLS - max(0, -dj)]
      ok = free[a] & free[b]
      rows.append(index[a][ok])
      cols.append(index[b][ok])
      costs.append(np.full(ok.sum(), np.hypot(di, dj) * RES))
    graph = coo_matrix(
      (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
      shape=(CELLS**2,) * 2,
    ).tocsr()
    corner = -0.5 * SIZE * np.array(terrain.terrain_origins.shape[:2])
    corner = corner + SIZE * np.array([level, column])

    def node(name: str) -> int:
      xy = terrain.flat_patches[name][level, column, pair, :2].cpu().numpy()  # noqa: B023
      i, j = np.floor((xy - corner) / RES + 1e-3).astype(int)  # noqa: B023
      return index[i, j]

    result.append(dijkstra(graph, directed=False, indices=node("start"))[node("goal")])
  return np.array(result)


def summarize(run: dict, shortest: np.ndarray, mask: np.ndarray) -> dict:
  outcome = run["outcome"][mask]
  ok = outcome == "success"
  result = {"局数": int(mask.sum())}
  result |= {label: float((outcome == k).mean()) for k, label in OUTCOMES.items()}
  best = shortest[mask]
  result["SPL"] = float((ok * best / np.maximum(run["length"][mask], best)).mean())
  result["成功用时s"] = float(run["seconds"][mask][ok].mean()) if ok.any() else None
  result["碰过障碍"] = float(run["touched"][mask].mean())
  result |= {f"碰到{d}方": float((run["side"][mask] == d).mean()) for d in DIRECTIONS}
  result["后退被限速"] = float(run["limited"][mask].mean())
  early = run["tracks"][mask][:, : round(5.0 / 0.1) + 1]
  result["前5秒走了m"] = float(np.linalg.norm(np.diff(early, axis=1), axis=-1).sum(1).mean())
  result["定位误差中位m"] = float(np.median(run["drift"][mask]))
  return result


def plot_tracks(env: ManagerBasedRlEnv, runs: dict, path: Path, envs: list[int]) -> None:
  """俯视轨迹图：同一个场景画出各方法的路线。"""
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  terrain = env.scene.terrain
  figure, axes = plt.subplots(2, -(-len(envs) // 2), figsize=(4 * len(envs) / 2, 8.5))
  for axis, i in zip(axes.flat, envs, strict=False):
    level, column = int(terrain.terrain_levels[i]), int(terrain.terrain_types[i])
    corner = SIZE * (np.array([level, column]) - np.array(terrain.terrain_origins.shape[:2]) / 2)
    top = room_cells(env, level, column, "top")
    axis.imshow(top.T, origin="lower", extent=(0, SIZE, 0, SIZE), cmap="Greys")
    for name, run in runs.items():
      track = run["tracks"][i] - corner
      label = f"{name.split()[0]}: {run['outcome'][i]}"
      axis.plot(track[:, 0], track[:, 1], label=label)
    start, goal = runs[next(iter(runs))]["start"][i], runs[next(iter(runs))]["goal"][i]
    axis.plot(*(start - corner), "go", *(goal - corner), "r*", markersize=12)
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    axis.set_title(f"{names[column]} level {level}")
    axis.legend(fontsize=7, loc="upper right")
  figure.tight_layout()
  figure.savefig(path, dpi=110)
  plt.close(figure)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--loco", required=True)
  parser.add_argument("--episodes", type=int, default=500, help="每档难度的局数")
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()
  out = args.out or args.checkpoint.parent / f"eval_{args.checkpoint.stem}"
  out.mkdir(parents=True, exist_ok=True)

  levels, columns, pairs, tiers = [], [], [], []
  for tier, tier_levels in TIERS.items():
    rooms = [(level, column) for level in tier_levels for column in range(10)]
    for i in range(args.episodes):
      level, column = rooms[i % len(rooms)]
      levels.append(level), columns.append(column)
      pairs.append(i // len(rooms) % 64), tiers.append(tier)
  env = make_env(args.loco, levels, columns, pairs)

  from navigation.model.load import load_policy

  obs, _ = env.reset()
  actor = load_policy(args.checkpoint, TensorDict(obs, batch_size=[env.num_envs]), DEVICE)

  def without_safety(obs: TensorDict) -> torch.Tensor:
    actor.safety_enabled = False
    action = actor(obs)
    actor.safety_enabled = True
    return action

  methods = {
    "1 直线": go_straight,
    "2 无安全层": without_safety,
    "3 本方案": actor,
    "4 真值感知": with_truth(actor),
  }
  shortest = shortest_paths(env)
  names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
  ground = np.array([GROUNDS[names[c].rsplit("_", 1)[0]] for c in columns])
  tier = np.array(tiers)
  runs, table = {}, {}
  for method, policy in methods.items():
    runs[method] = run = rollout(env, policy, limit_reverse=method[0] != "4")
    masks = {f"难度{t}": tier == t for t in TIERS}
    masks |= {g: ground == g for g in GROUNDS.values()}
    table[method] = {k: summarize(run, shortest, m) for k, m in masks.items() if m.any()}
    print(f"{method} 完成", flush=True)
  (out / "results.json").write_text(json.dumps(table, ensure_ascii=False, indent=2))

  columns_shown = [*OUTCOMES.values(), "碰过障碍"]
  print("\n| 分组 | 方法 | 局数 | " + " | ".join(columns_shown) + " | SPL | 用时 s |")
  print("|" + "---|" * (len(columns_shown) + 5))
  for group in table["1 直线"]:
    for method, groups in table.items():
      r = groups[group]
      rates = " | ".join(f"{r[c]:.1%}" for c in columns_shown)
      seconds = "—" if r["成功用时s"] is None else f"{r['成功用时s']:.1f}"
      print(f"| {group} | {method} | {r['局数']} | {rates} | {r['SPL']:.2f} | {seconds} |")
  extra = [*(f"碰到{d}方" for d in DIRECTIONS), "后退被限速", "前5秒走了m"]
  print("\n| 分组 | 方法 | " + " | ".join(extra) + " |\n|" + "---|" * (len(extra) + 2))
  for group in table["1 直线"]:
    for method, groups in table.items():
      *rates, early = (groups[group][k] for k in extra)
      shown = " | ".join(f"{r:.1%}" for r in rates)
      print(f"| {group} | {method} | {shown} | {early:.1f} |")
  middle = np.flatnonzero(tier == "中")
  plot_tracks(env, runs, out / "tracks.png", middle[:8].tolist())
  print(f"结果和轨迹图：{out}")


if __name__ == "__main__":
  main()
