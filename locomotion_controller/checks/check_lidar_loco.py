"""新运控的快速检查，任何一项不通过都会报错退出。约 1 分钟。

用法：python locomotion_controller/checks/check_lidar_loco.py
"""

import _common as c
import torch
from dataclasses import asdict

from lidar_loco.kinematics import foot_positions
from lidar_loco.model import LidarActor
from lidar_loco.rl_cfg import lidar_loco_runner_cfg
from lidar_loco.runner import LidarLocoRunner
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz

torch.manual_seed(0)
env = c.make_env(["pyramid_stairs", "sparse_obstacles", "random_rough"], 12, rows=3)
env.reset()
manager, robot, perception = env.observation_manager, env.scene["robot"], env.perception

# 1. 观测分组和维度。
dims = manager.group_obs_dim
assert dims["deploy_proprio"] == (6, 45) and dims["deploy_map"] == (374,), dims
assert dims["privileged"] == (259,) and dims["privileged_velocity"] == (3,), dims
runner_cfg = lidar_loco_runner_cfg()
for group in runner_cfg.obs_groups["actor"]:
  assert group.startswith("deploy_"), f"actor 使用了特权观测 {group}"
  for term in manager.active_terms[group]:
    term_cfg = manager.get_term_cfg(group, term)
    assert term != "base_lin_vel", "actor 使用了真值线速度"
    sensor = term_cfg.params.get("sensor_name", "")
    assert "terrain_scan" not in sensor and "lin_vel" not in sensor, sensor
print("通过 1：actor 只用可部署观测；维度 6×45、374、critic 259")

# 2. 腿部正运动学与仿真一致。
sites, _ = robot.find_sites(("FR", "FL", "RR", "RL"), preserve_order=True)
offset = robot.data.site_pos_w[:, sites] - robot.data.root_link_pos_w.unsqueeze(1)
quat = robot.data.root_link_quat_w.unsqueeze(1).expand(-1, 4, -1)
error = (quat_apply_inverse(quat, offset) - foot_positions(robot.data.joint_pos)).abs()
assert error.max() < 1e-3, error.max()
print(f"通过 2：足端位置与仿真最大相差 {error.max() * 1000:.2f} mm")

# 3. 187 点的顺序、正负号，用真值位姿和无噪声雷达拼图，与真值逐点比较。
cfg = perception.cfg
for name in ("range_noise", "point_dropout", "gyro_noise", "tilt_bias", "joint_noise"):
  setattr(cfg, name, 0.0)
cfg.truth_pos_noise = cfg.truth_yaw_noise = 0.0
perception.truth_ratio = 1.0
env.reset()
n = env.num_envs
yaw = torch.rand(n, device=env.device) * 6.28
start = robot.data.root_link_pos_w[:, :2].clone()
for step in range(150):  # 直接摆放机身，以 1 m/s 前进 3 m，带俯仰和横滚
  t = torch.full((n,), step * 0.02, device=env.device)
  heading = yaw + 0.3 * t
  ground = robot.data.root_link_pos_w[:, 2] - c.truth_heights(env, "terrain_scan_top")[:, 93]
  xy = start + torch.stack([yaw.cos(), yaw.sin()], -1) * (t.unsqueeze(-1) - 1.5)
  pos = torch.cat([xy, ground.unsqueeze(-1) + 0.33], -1)
  quat = quat_from_euler_xyz(0.1 * torch.sin(5 * t), 0.1 * torch.cos(4 * t), heading)
  robot.write_root_link_pose_to_sim(torch.cat([pos, quat], -1))
  env.sim.forward()
  env.sim.sense()
  perception.refresh()
true_pos, true_yaw = perception.true_pose()
assert (perception.loc.pos - true_pos).abs().max() < 1e-4
truth = c.truth_heights(env, "terrain_scan_top")
assert truth.std(dim=1).max() > 0.05, "地形太平，测不出顺序错误"
seen = perception.seen


def median_error(candidate: torch.Tensor) -> float:
  # 只看有起伏的狗，平地上顺序错了也看不出来。
  rough = (truth.std(dim=1) > 0.03).unsqueeze(-1) & seen
  return (candidate - truth)[rough].abs().mean().item()


grid = perception.heights.view(n, 11, 17)
result = {
  "正确顺序": median_error(perception.heights),
  "前后颠倒": median_error(grid.flip(2).flatten(1)),
  "左右颠倒": median_error(grid.flip(1).flatten(1)),
  "正负颠倒": median_error(0.66 - perception.heights),
}
print("  平均误差 m：", {k: round(v, 4) for k, v in result.items()})
best = result.pop("正确顺序")
assert best < 0.04 and best * 1.5 < min(result.values()), "187 点顺序或正负号不对"
print(f"通过 3：高度图与真值逐点一致，已看到 {seen.float().mean() * 100:.0f}%")

# 4. 整图失效：是否看到过全为 0，高度为脚下地面。
perception.force_blackout = True
env.sim.sense()
perception.refresh()
assert not perception.seen.any()
assert (perception.heights == perception.drop.unsqueeze(-1)).all()
perception.force_blackout = False
print("通过 4：整图失效时按没看到处理")

# 5. PPO 的梯度不进入估计器；估计速度传到了定位模块。
runner = LidarLocoRunner(RslRlVecEnvWrapper(env), asdict(runner_cfg), device=c.DEVICE)
actor = runner.alg.get_policy()
assert isinstance(actor, LidarActor)
obs = runner.env.get_observations().to(c.DEVICE)
actor(obs).square().sum().backward()
assert all(p.grad is None for p in actor.estimator.parameters())
assert all(p.grad is not None for p in actor.mlp.parameters())
with torch.inference_mode():
  runner.alg.act(obs)
  assert torch.equal(perception._velocity, actor.estimate_velocity(obs))
print("通过 5：估计器与 PPO 梯度隔离，估计速度已接入定位")

# 6. 速度推算：给它无噪声的真值速度走 4 s（旧运控，含转弯），应与真值位姿基本重合。
cfg.gyro_bias = 0.0
perception.truth_ratio = 0.0
old = c.OldPolicy()
command = torch.tensor([[0.6, 0.0, 0.4]], device=env.device).repeat(n, 1)
drift = torch.zeros(n, device=env.device)
alive = torch.ones(n, dtype=torch.bool, device=env.device)
with torch.inference_mode():
  obs, _ = env.reset()
  start = robot.data.root_link_pos_w[:, :2].clone()
  for _ in range(200):
    c.set_command(env, command)
    proprio = obs["deploy_proprio"][:, -1].clone()
    proprio[:, 6:9] = command
    velocity = robot.data.root_link_lin_vel_b.clone()
    perception.set_velocity(velocity)
    obs, _, terminated, truncated, _ = env.step(
      old(proprio, velocity, c.truth_heights(env, "terrain_scan"))
    )
    alive &= ~(terminated | truncated)
    true_pos, _ = perception.true_pose()
    drift = torch.where(alive, (perception.loc.pos - true_pos).norm(dim=-1), drift)
walked = (robot.data.root_link_pos_w[:, :2] - start).norm(dim=-1)[alive].mean()
assert alive.sum() >= n // 2 and walked > 1.0
assert drift[alive].max() < 0.08, drift[alive]
print(f"通过 6：速度推算平均走出 {walked:.1f} m，最大偏差 {drift[alive].max() * 100:.1f} cm")
print("全部通过")
