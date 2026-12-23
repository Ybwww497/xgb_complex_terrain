"""导航训练前的检查（方案 8.4、8.5、8.8 节）。不给项目名则依次全跑。

  safety  安全层的数值：方向、修正量、上限、窄通道
  parity  导航环境里的运控，与运控训练环境里的观测和动作是否一致
  rays    雷达射线与真值射线的误差；最陡的斜坡、台阶是否被误判为障碍
  wall    直冲墙壁：有安全层时应停住，没有时应撞上
  reverse 身后有没见过的墙时命令后退：应不撞；走过一段再原路后退：应能退
  run     不训练，用"直线奔向终点"跑通环境，统计结局并画轨迹
用法：python navigation/checks/check_navigation.py [项目 ...] [--loco <运控 model_*.pt>]
不给 --loco 时用旧运控 model_9999（读真值地形和速度）代替，只用来检查环境本身。
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "locomotion_controller/checks")]

import navigation  # noqa: E402,F401  设置导入路径

import torch  # noqa: E402
from _common import OldPolicy  # noqa: E402

from navigation import evaluate as ev  # noqa: E402
from navigation.env.env_cfg import nav_env_cfg  # noqa: E402
from navigation.model.safety import SafetyLayer  # noqa: E402
from perception.mapping import LocalGrid, rotate_xy  # noqa: E402

DEVICE = ev.DEVICE


def use_old_controller(env) -> None:
  """旧运控代替新运控。它没见过墙，高度图里出现墙就会乱走，所以只给它看地面。"""
  old, data, truth = OldPolicy(), env.nav.robot.data, env.nav.truth
  points = env.perception._grid

  def act(obs):
    xy = data.root_link_pos_w
    ground, _ = truth.lookup(truth.ground, rotate_xy(points, data.heading_w) + xy[:, None, :2])
    velocity = data.root_link_lin_vel_b.clone()
    return old(obs["deploy_proprio"][:, -1], velocity, xy[:, 2:3] - ground), velocity

  env.action_manager.get_term("velocity").locomotion = act


def make_env(loco: str, levels, columns, pairs):
  env = ev.make_env(loco, levels, columns, pairs)
  if not loco:
    use_old_controller(env)
  return env


def check_safety(loco: str) -> None:
  grid = LocalGrid(DEVICE)
  angles = grid.angles
  layer = SafetyLayer(angles).to(DEVICE)
  one = torch.ones(1, 1, device=DEVICE)

  def act(u, rays, alpha=1.0):
    u = torch.tensor([u], device=DEVICE, dtype=torch.float)
    return layer(u, rays.view(1, -1), alpha * one)[0].tolist()

  def walls(*planes) -> torch.Tensor:
    """每个平面：（法向角度，距离）。返回到最近平面的射线距离。"""
    rays = torch.full_like(angles, 3.0)
    for direction, distance in planes:
      c = torch.cos(angles - direction)
      rays = torch.where(c > 1e-3, torch.minimum(rays, distance / c.clamp(min=1e-3)), rays)
    return rays

  pi = torch.pi
  free = act([1.0, 0.2, 0.3], walls())
  assert max(abs(a - b) for a, b in zip(free, [1.0, 0.2, 0.3])) < 1e-5, free
  # 障碍在左前方 45°：应向右后方修正。
  vx, vy, wz = act([0.5, 0.5, 0.1], walls((pi / 4, 0.35)))
  assert vx < 0.5 and vy < 0.5 and abs(wz - 0.1) < 1e-6, (vx, vy, wz)
  print(f"  左前方有墙：(0.50, 0.50) → ({vx:.2f}, {vy:.2f})，向右后方修正")
  for distance, expected in ((0.43, 0.0), (0.28, -0.19)):  # 方案 8.4 节的计算值
    vx = act([1.0, 0.0, 0.0], walls((0.0, distance)))[0]
    print(f"  正对墙 {distance} m：1.00 → {vx:.2f} m/s（方案计算值 {expected}）")
    assert abs(vx - expected) < 0.05
  close = act([1.0, 0.0, 0.0], walls((0.0, 0.05)), alpha=20.0)
  assert abs(close[0] + 0.5) < 1e-3, close  # 上限 1.5：1.0 → −0.5
  print("  通道中偏离中线 2 cm、以 0.8 m/s 前进时的横向修正：")
  for width in (0.8, 1.0, 1.2):
    side = act([0.8, 0.0, 0.0], walls((pi / 2, width / 2 - 0.02), (-pi / 2, width / 2 + 0.02)))
    print(f"    宽 {width} m：vy = {side[1]:+.2f}")
    assert width < 1.0 or abs(side[1]) < 0.3, "1.0 m 宽的通道里不应明显抖动"
  # 真值几何 → 高度网格 → 射线：确认网格的左右、前后没有弄反。
  height = torch.where(
    (grid.xy - torch.tensor([1.0, 1.0], device=DEVICE)).abs().amax(-1) < 0.25, 0.6, 0.0
  )
  rays = grid.rays(height.view(1, -1), torch.ones(1, 6400, dtype=torch.bool, device=DEVICE))
  nearest = float(angles[rays[0].argmin()])
  assert abs(nearest - pi / 4) < 0.25, nearest
  print(f"  左前方 45° 的箱子：最近的射线在 {nearest * 180 / pi:.0f}°，{float(rays.min()):.2f} m")


def check_parity(loco: str) -> None:
  """两个环境放在同一个房间、同样的初始状态，给同样的固定指令，逐步比较。"""
  from lidar_loco.env_cfgs import lidar_loco_env_cfg
  from mjlab.envs import ManagerBasedRlEnv
  from perception.lidar import Mid360PatternCfg

  # 去掉所有随机量，剩下的差别只能来自刷新顺序。
  original = Mid360PatternCfg.directions
  Mid360PatternCfg.directions = lambda self, k, _a, _b, dev: original(self, k, 0.0, 0.0, dev)

  def quiet(cfg):
    cfg.seed = cfg.scene.terrain.terrain_generator.seed = 7
    cfg.scene.num_envs = 2
    cfg.curriculum = {}
    cfg.observations["deploy_proprio"].enable_corruption = False
    p = cfg.observations["deploy_map"].terms["heights"].params["perception"]
    p.map_errors = False
    for name in ("range_noise", "point_dropout", "gyro_noise", "gyro_bias"):
      setattr(p, name, 0.0)
    p.tilt_bias = p.joint_noise = 0.0
    cfg.events = {k: v for k, v in cfg.events.items() if v.mode == "reset"}
    return cfg

  nav_cfg = quiet(nav_env_cfg(loco))
  loco_cfg = lidar_loco_env_cfg()
  loco_cfg.scene.terrain = quiet(nav_env_cfg(loco)).scene.terrain
  loco_cfg.scene.entities["robot"].spec_fn = nav_cfg.scene.entities["robot"].spec_fn
  loco_cfg = quiet(loco_cfg)
  loco_cfg.commands["twist"].resampling_time_range = (1e9, 1e9)
  loco_cfg.commands["twist"].heading_command = False
  loco_cfg.commands["twist"].rel_heading_envs = 0.0
  loco_cfg.commands["twist"].ranges.heading = None
  loco_cfg.terminations = {"time_out": loco_cfg.terminations["time_out"]}

  a, b = ManagerBasedRlEnv(nav_cfg, DEVICE), ManagerBasedRlEnv(loco_cfg, DEVICE)
  for env in (a, b):
    env.scene.terrain.terrain_levels[:] = 5
    env.scene.terrain.terrain_types[:] = torch.tensor([4, 8], device=DEVICE)  # 台阶、起伏
  a.nav.fixed_pair = torch.zeros(2, dtype=torch.long, device=DEVICE)
  if not loco:
    use_old_controller(a)
  term = a.action_manager.get_term("velocity")
  policy = term.locomotion
  a.reset()
  b.reset()
  # 把 b 的状态设成与 a 相同，再重新算一次观测。
  a_data = a.nav.robot.data
  robot, ids = b.scene["robot"], torch.arange(2, device=DEVICE)
  pose = torch.cat([a_data.root_link_pos_w, a_data.root_link_quat_w], dim=-1).clone()

  def same_start(env, env_ids):
    del env, env_ids
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(2, 6, device=DEVICE), env_ids=ids)

  b.event_manager.get_term_cfg("reset_base").func = same_start
  b.event_manager.get_term_cfg("reset_base").params = {}
  command = torch.tensor([[0.6, 0.1, 0.2]] * 2, device=DEVICE)

  records: list = []

  def recording(obs):
    action, velocity = policy(obs)
    records.append(
      tuple(x.clone() for x in (obs["deploy_proprio"], obs["deploy_map"], action, velocity))
    )
    return action, velocity

  term.locomotion = recording
  a.perception.lidar.scan_id = b.perception.lidar.scan_id = 2
  a.reset()
  b.reset()
  steps = 10
  for _ in range(steps):
    term.command[:] = command  # 平滑后仍是 command
    a.step(command)

  # 用 a 的记录驱动 b，观测应逐步相同。
  worst = [0.0, 0.0]
  twist = b.command_manager.get_term("twist")
  for proprio, terrain, action, velocity in records:
    twist.vel_command_b[:] = command
    ours, theirs = proprio, b.obs_buf["deploy_proprio"].clone()
    buffer = b.observation_manager._group_obs_term_history_buffer["deploy_proprio"]["command"]
    buffer._buffer[buffer._pointer] = command
    theirs[:, -1, 6:9] = command
    # 第一帧之前的历史由重置时的指令回填，两边不同（0 与随机指令），不参与比较。
    if proprio is records[0][0]:
      buffer._buffer[:] = command
      theirs[..., 6:9] = ours[..., 6:9]
    first = min(len(ours[0]), 6)
    difference = (ours - theirs)[:, :first].abs()
    difference[..., 6:9] *= (ours[..., 6:9] != 0).float()
    worst[0] = max(worst[0], float(difference.max()))
    worst[1] = max(worst[1], float((terrain - b.obs_buf["deploy_map"]).abs().max()))
    b.perception.set_velocity(velocity)
    b.step(action)
  Mid360PatternCfg.directions = original
  print(f"  {steps * 5} 个运控步：本体观测最大差 {worst[0]:.1e}，高度图观测最大差 {worst[1]:.1e}")
  assert max(worst) < 1e-3, "导航环境中的运控观测与训练环境不一致"


def check_rays(loco: str) -> None:
  """最难一级的全部 10 个房间各 2 只狗，走直线，逐步比较。"""
  columns = list(range(10)) * 2
  env = make_env(loco, [9] * 20, columns, [k // 10 for k in range(20)])
  names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
  obs, _ = env.reset()
  truth, grid = env.nav.truth, env.nav.grid
  front = grid.angles.cos() >= 0.5 - 1e-4
  stats: dict[str, torch.Tensor] = {}
  for step in range(50):
    policy_obs = ev.TensorDict(obs, batch_size=[20])
    obs, *_ = env.step(ev.go_straight(policy_obs))
    if step < 10:
      continue
    data = env.nav.robot.data
    xy = data.root_link_pos_w[:, :2]
    lidar = env.perception.local_view()[1]
    exact = env.nav.local_view()[1]
    # 只留本房间的地面，去掉障碍和墙：射线应全部为 3 m，否则就是把地形误判成障碍。
    points = grid.points(xy, data.heading_w)
    ground = truth.lookup(truth.ground, points)[0]
    ground = ground - truth.lookup(truth.ground, xy)[0].unsqueeze(-1)
    room = (xy / ev.SIZE).floor().unsqueeze(1)
    seen = ((points / ev.SIZE).floor() == room).all(dim=-1)
    bare = grid.rays(ground, seen)
    # 误报：雷达射线比真值短 0.3 m 以上。漏报：2 m 内有障碍，雷达射线却长 0.3 m 以上。
    error = lidar - exact
    for i, column in enumerate(columns):
      name = names[column].rsplit("_", 1)[0]
      total = stats.setdefault(name, torch.zeros(9, device=DEVICE))
      for k, part in enumerate((front, ~front)):
        near = part & (exact[i] < 2.0)
        total[4 * k : 4 * k + 4] += torch.stack(
          [
            (error[i] < -0.3)[part].sum(),
            part.sum(),
            (error[i] > 0.3)[near].sum(),
            near.sum(),
          ]
        )
      total[8] += (bare[i] < 3.0).sum()
  print("  前方为 ±60°，其余为侧后方（雷达盲区，只能靠之前看到的）")
  print("  | 地面（第 9 级） | 地形误判 | 前方误报 | 前方漏报 | 侧后误报 | 侧后漏报 |")
  print("  |---|---|---|---|---|---|")
  for name, t in stats.items():
    rates = " | ".join(f"{float(t[k] / t[k + 1]):.1%}" for k in (0, 2, 4, 6))
    print(f"  | {ev.GROUNDS[name]} | {float(t[8]):.0f} 条 | {rates} |")
  assert all(t[8] == 0 for t in stats.values()), "地形本身被判为障碍"


def check_wall(loco: str) -> None:
  """平地房间，终点放在最近的墙后面，直线冲过去。前 4 只没有安全层，后 4 只有，场景相同。"""
  env = make_env(loco, [0] * 8, [0, 1, 2, 3] * 2, [0] * 8)
  layer = SafetyLayer(env.nav.grid.angles).to(DEVICE)
  safe = torch.arange(8, device=DEVICE) >= 4
  alpha = torch.ones(8, 1, device=DEVICE)
  obs, _ = env.reset()
  nav, data = env.nav, env.nav.robot.data
  xy = data.root_link_pos_w[:, :2]
  centers = (xy / ev.SIZE).floor() * ev.SIZE + ev.SIZE / 2
  offset = xy - centers
  axis = offset.abs().argmax(dim=-1, keepdim=True)
  side = torch.where(offset.gather(1, axis) >= 0, 1.0, -1.0)
  goal = nav.goal_w.clone()
  goal[:, :2] = xy.scatter(1, axis, centers.gather(1, axis) + side * 9.0)
  crashed = torch.zeros(8, dtype=torch.bool, device=DEVICE)
  closest = torch.full((8,), 9.0, device=DEVICE)
  for _ in range(80):
    nav.goal_w[:] = goal
    u = ev.go_straight(ev.TensorDict(obs, batch_size=[8]))
    u = torch.where(safe.unsqueeze(-1), layer(u, obs["nav_rays"], alpha), u)
    obs, *_ = env.step(u)
    crashed |= env.termination_manager.get_term("hard_collision")
    closest = torch.where(crashed, closest, closest.minimum(nav.rays.min(dim=-1).values))
  for label, group in (("无安全层", ~safe), ("有安全层", safe)):
    count, distance = int(crashed[group].sum()), float(closest[group].min())
    print(f"  {label}：4 只中撞墙 {count} 只，机身中心离障碍最近 {distance:.2f} m")
  assert crashed[safe].sum() < crashed[~safe].sum(), "安全层没有减少撞墙"


def check_reverse(loco: str) -> None:
  """狗背对墙，尾后约 1 m 是墙，雷达看不到。前 4 只不限制后退，后 4 只限制。"""
  env = make_env(loco, [0] * 8, [0, 1, 2, 3] * 2, [0] * 8)
  term, nav = env.action_manager.get_term("velocity"), env.nav
  terrain, data = env.scene.terrain, nav.robot.data
  # 第 0 对起点的朝向是 +x。放到 x 方向的墙前 1.3 m，选一处前后左右都空的 y。
  for column in range(4):
    top = torch.tensor(ev.room_cells(env, 0, column, "top"))
    clear = [y for y in range(12, 88) if float(top[6:60, y - 6 : y + 6].max()) < 0.1]
    assert clear, "这个房间里找不到空地"
    corner = ev.SIZE * (
      torch.tensor([0.0, column]) - torch.tensor(terrain.terrain_origins.shape[:2]) / 2
    )
    spot = corner + torch.tensor([1.8, clear[len(clear) // 2] * 0.1])
    terrain.flat_patches["start"][0, column, 0, :2] = spot.to(DEVICE)
  limited = torch.arange(8, device=DEVICE) >= 4
  term.limit_reverse[:] = limited
  back = torch.tensor([[-0.5, 0.0, 0.0]] * 8, device=DEVICE)

  env.reset()
  # 后退时后腿比机身先碰到墙，所以统计机身和腿的任何接触。
  crashed = torch.zeros(8, dtype=torch.bool, device=DEVICE)
  body = crashed.clone()
  for _ in range(45):
    env.step(back)
    crashed |= ev.touching(env)
    body |= env.termination_manager.get_term("hard_collision")
  print(f"  直接后退：不限制时 4 只撞 {int(crashed[~limited].sum())} 只，"
        f"限制时撞 {int(crashed[limited].sum())} 只（其中机身撞到 {int(body.sum())} 只）")
  env.reset()
  start_seen = term.rear_seen[limited].mean()
  for _ in range(25):
    env.step(-back * 1.6)
  walked_seen = term.rear_seen[limited].mean()
  speeds = []
  for step in range(18):
    env.step(back)
    if step >= 8:
      speeds.append(data.root_link_lin_vel_b[limited, 0].clone())
  speed = float(torch.stack(speeds).mean())
  print(f"  身后看清的比例：开局 {start_seen:.0%}，前进约 2 m 后 {walked_seen:.0%}；"
        f"此时后退速度 {speed:.2f} m/s")
  assert crashed[~limited].any() and not crashed[limited].any(), "限制后退没有起作用"
  assert speed < -0.3, "走过的路也退不回去"


def check_run(loco: str) -> None:
  rooms = [(level, column) for level in (0, 4, 9) for column in (0, 4, 6, 8)]
  env = make_env(loco, [r[0] for r in rooms], [r[1] for r in rooms], [0] * len(rooms))
  assert torch.isfinite(torch.tensor(ev.shortest_paths(env))).all(), "有起点到不了终点"
  run = ev.rollout(env, ev.go_straight, max_steps=250)
  print("  结局：", {ev.OUTCOMES[k]: v for k, v in Counter(run["outcome"]).items()})
  print(f"  定位误差中位 {float(torch.tensor(run['drift']).median()):.2f} m")
  out = ROOT / "logs/navigation_check"
  out.mkdir(parents=True, exist_ok=True)
  ev.plot_tracks(env, {"straight": run}, out / "tracks.png", list(range(8)))
  print(f"  轨迹图：{out / 'tracks.png'}")


CHECKS = {
  "safety": check_safety,
  "parity": check_parity,
  "rays": check_rays,
  "wall": check_wall,
  "reverse": check_reverse,
  "run": check_run,
}

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("items", nargs="*", choices=[*CHECKS, []], default=list(CHECKS))
  parser.add_argument("--loco", default="")
  args = parser.parse_args()
  for item in args.items:
    print(f"[{item}]", flush=True)
    CHECKS[item](args.loco)
    print("  通过", flush=True)
