"""阶段 1 测速：环境数 × 射线数的每轮耗时和显存（方案 5.6 节）。在训练服务器上运行。

用法：python locomotion_controller/checks/benchmark.py [--envs 4096 2048] [--rays 400 200]
每种组合在单独的进程里做 12 轮真实训练，取后 8 轮的平均值。
"""

import argparse
import subprocess
import sys
import tempfile
import time

import _common as c
import torch


def worker(num_envs: int, rays: int, iterations: int) -> None:
  from dataclasses import asdict

  from lidar_loco.env_cfgs import lidar_loco_env_cfg
  from lidar_loco.rl_cfg import lidar_loco_runner_cfg
  from lidar_loco.runner import LidarLocoRunner
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  cfg = lidar_loco_env_cfg()
  cfg.scene.num_envs = num_envs
  lidar = next(s for s in cfg.scene.sensors if s.name == "lidar")
  lidar.pattern.rays_per_step = rays
  agent = lidar_loco_runner_cfg()
  agent.logger = "tensorboard"
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=c.DEVICE))
  times: list[float] = []
  with tempfile.TemporaryDirectory() as log_dir:
    runner = LidarLocoRunner(env, asdict(agent), log_dir, c.DEVICE)
    update = runner.alg.update

    def timed_update():
      losses = update()
      if torch.cuda.is_available():
        torch.cuda.synchronize()
      times.append(time.time())
      return losses

    runner.alg.update = timed_update
    runner.learn(iterations, init_at_random_ep_len=True)
  skip = min(3, iterations - 2)
  seconds = (times[-1] - times[skip]) / (len(times) - 1 - skip)
  memory = 0.0
  if torch.cuda.is_available():  # 包含 Warp 占用的显存
    free, total = torch.cuda.mem_get_info()
    memory = (total - free) / 2**30
  print(f"RESULT {seconds:.3f} {memory:.1f}", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--envs", type=int, nargs="+", default=[4096, 2048])
  parser.add_argument("--rays", type=int, nargs="+", default=[400, 200])
  parser.add_argument("--iterations", type=int, default=12)
  parser.add_argument("--worker", action="store_true")
  args = parser.parse_args()
  if args.worker:
    worker(args.envs[0], args.rays[0], args.iterations)
    return
  rows = []
  for num_envs in args.envs:
    for rays in args.rays:
      print(f"测试 {num_envs} 环境 × {rays * 5} 射线/帧 ……", flush=True)
      command = [sys.executable, __file__, "--worker", "--envs", str(num_envs)]
      command += ["--rays", str(rays), "--iterations", str(args.iterations)]
      out = subprocess.run(command, cwd=c.ROOT, capture_output=True, text=True)
      found = [x for x in out.stdout.splitlines() if x.startswith("RESULT")]
      if out.returncode != 0 or not found:
        oom = "out of memory" in (out.stdout + out.stderr).lower()
        rows.append((num_envs, rays, "显存不足" if oom else "失败", "", ""))
        if not oom:
          print(out.stderr[-3000:])
        continue
      seconds, memory = map(float, found[0].split()[1:])
      hours = f"{seconds * 10000 / 3600:.1f}"
      rows.append((num_envs, rays, f"{seconds:.2f}", f"{memory:.1f}", hours))
  print("\n| 环境数 | 射线/步 | 射线/帧 | 秒/轮 | 整卡已用显存 GB | 10000 轮预计小时 |")
  print("|---|---|---|---|---|---|")
  for num_envs, rays, seconds, memory, hours in rows:
    print(f"| {num_envs} | {rays} | {rays * 5} | {seconds} | {memory} | {hours} |")


if __name__ == "__main__":
  main()
