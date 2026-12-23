"""
Standalone WASD manual teleoperation script for XGB in mjlab.

Usage:
  .mjlab/.venv/bin/python locomotion_controller/play_manual.py Mjlab-Velocity-Rough-XGB \
    --checkpoint-file logs/rsl_rl/xgb_complex_terrain/2026-11-10_14-47-29/model_9999.pt \
    --num-envs 1 \
    --viewer native
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import inspect
import os
from pathlib import Path
import select
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))  # 仓库根目录，用于导入 perception

import torch

import lidar_loco  # noqa: E402,F401  (registers Mjlab-Velocity-Lidar-XGB)
import xgb_ct  # noqa: E402,F401  (registers Mjlab-Velocity-Rough-XGB)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import (  # noqa: E402
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
)
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer  # noqa: E402

ANSI_ARROWS = {"[A": "w", "[B": "s", "[D": "q", "[C": "e"}
GLFW_ARROWS = {265: "w", 264: "s", 263: "q", 262: "e"}


class KeyboardController:                

  """ 把按键转换成目标速度 [vx, vy, wz]，分别对应前后移动、左右平移和转向。
      比如 W 增加向前的目标速度，`X` 把三个目标速度都清零。"""
  
  def __init__(self, ad_turn: bool = False) -> None:
    self.cmd = [0.0, 0.0, 0.0]  # [vx, vy, wz]
    self.limits = ((-1.0, 1.5), (-0.8, 0.8), (-1.2, 1.2))
    self.key_deltas = {
      "w": (0, +0.2),
      "s": (0, -0.2),
      #"a": (2, +0.25) if ad_turn else (1, +0.2),
      "a": (1, +0.2), 
      #"d": (2, -0.25) if ad_turn else (1, -0.2),  
      "d": (1, -0.2),   
      "q": (2, +0.25),
      "e": (2, -0.25),
    }
    self._lock = threading.Lock()
    self._stop_evt = threading.Event()
    self._thread: threading.Thread | None = None
    self._fd: int | None = None
    self._old_tty = None

  def get(self) -> tuple[float, float, float]:
    with self._lock:
      return self.cmd[0], self.cmd[1], self.cmd[2]

  def _print_status(self) -> None:
    vx, vy, wz = self.cmd
    sys.stdout.write(
      f"\r[WASD] vx={vx:+.2f} m/s | vy={vy:+.2f} m/s | wz={wz:+.2f} rad/s   "
    )
    sys.stdout.flush()

  def handle_key(self, ch: str) -> bool:
    k = ch.lower()
    with self._lock:
      if k in ("x", "0"):
        self.cmd[:] = [0.0, 0.0, 0.0]
      elif k in self.key_deltas:
        axis, delta = self.key_deltas[k]
        lo, hi = self.limits[axis]
        val = max(lo, min(hi, self.cmd[axis] + delta))
        self.cmd[axis] = 0.0 if abs(val) < 1e-3 else val
      else:
        return False
      self._print_status()
      return True

  def handle_glfw_key(self, keycode: int) -> None:
    if keycode == 259:  # Backspace
      self.handle_key("x")
    elif keycode in GLFW_ARROWS:
      self.handle_key(GLFW_ARROWS[keycode])
    elif 0 <= keycode < 128:
      self.handle_key(chr(keycode))

  def _tty_loop(self) -> None:
    assert self._fd is not None
    while not self._stop_evt.is_set():
      if not select.select([self._fd], [], [], 0.05)[0]:
        continue
      ch = os.read(self._fd, 1).decode("utf-8", errors="ignore")
      if ch == "\x1b" and select.select([self._fd], [], [], 0.01)[0]:
        seq = os.read(self._fd, 2).decode("utf-8", errors="ignore")
        if seq in ANSI_ARROWS:
          self.handle_key(ANSI_ARROWS[seq])
      elif ch:
        self.handle_key(ch)

  def __enter__(self) -> KeyboardController:
    if os.name == "posix" and sys.stdin.isatty():
      import termios
      import tty

      self._fd = sys.stdin.fileno()
      self._old_tty = termios.tcgetattr(self._fd)
      tty.setcbreak(self._fd)
      self._thread = threading.Thread(target=self._tty_loop, daemon=True)
      self._thread.start()
    self._print_status()
    return self

  def __exit__(self, *_exc) -> None:
    self._stop_evt.set()
    if self._thread is not None:
      self._thread.join(timeout=0.2)
    if self._fd is not None and self._old_tty is not None:
      import termios

      termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_tty)
    print()


def disable_random_twist(env_cfg) -> None:
  """关闭仿真环境自动生成的随机速度指令，让键盘设定的速度持续生效。这里的 twist 指速度指令"""
  twist_cfg = env_cfg.commands["twist"]
  twist_cfg.resampling_time_range = (1e9, 1e9)
  twist_cfg.rel_standing_envs = 0.0
  if hasattr(twist_cfg, "rel_heading_envs"):
    twist_cfg.rel_heading_envs = 0.0
  if hasattr(twist_cfg, "heading_command"):
    twist_cfg.heading_command = False
  if hasattr(twist_cfg.ranges, "heading"):
    twist_cfg.ranges.heading = None  
  twist_cfg.ranges.lin_vel_x = (0.0, 0.0)
  twist_cfg.ranges.lin_vel_y = (0.0, 0.0)
  twist_cfg.ranges.ang_vel_z = (0.0, 0.0)


def parse_args() -> argparse.Namespace:
  """读取命令行参数，比如模型权重文件、运行设备、查看器类型，以及 A/D 用来平移还是转向。"""
  parser = argparse.ArgumentParser(description="Manual WASD play script for XGB.")
  parser.add_argument("task_id", nargs="?", default=xgb_ct.TASK_ID)     # TASK_ID = "Mjlab-Velocity-Rough-XGB" 这句话在xgb_ct里init.py定义的
  parser.add_argument("--checkpoint-file", default="logs/rsl_rl/xgb_complex_terrain/2026-11-10_14-47-29/model_9999.pt") # required=True意为必须显式传参
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--viewer", choices=("native", "viser"), default="native")    # native是在mujoco原生窗口仿真，viser是在浏览器仿真
  # parser.add_argument(
  #   "--ad-turn", action="store_true", help="Map A/D to yaw turn instead of strafe."
  # )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  # 1. Load configs and disable random velocity commands.
  env_cfg = load_env_cfg(args.task_id, play=True)
  agent_cfg = load_rl_cfg(args.task_id)
  env_cfg.scene.num_envs = args.num_envs
  disable_random_twist(env_cfg)

  # 2. Build environment and load trained policy (same flow as mjlab/scripts/play.py).
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=getattr(agent_cfg, "clip_actions", None))

  runner_cls = load_runner_cls(args.task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  load_sig = inspect.signature(runner.load).parameters
  load_kwargs = {"map_location": device}
  if "load_cfg" in load_sig:
    load_kwargs["load_cfg"] = {"actor": True}
  if "strict" in load_sig:
    load_kwargs["strict"] = True
  runner.load(args.checkpoint_file, **load_kwargs)
  policy = runner.get_inference_policy(device=device)

  # 3. Wrap policy to write manual keyboard velocity into the twist command each step.
  twist_term = env.unwrapped.command_manager.get_term("twist")
  #controller = KeyboardController(ad_turn=args.ad_turn)
  controller = KeyboardController()   

  def manual_policy(obs):
    vx, vy, wz = controller.get()
    cmd = getattr(twist_term, "vel_command_b", twist_term.command) # getattr()函数，去twist_term里找vel_command_b赋值给cmd，如果没有这个属性，就用twist_term.command
    cmd[:, 0], cmd[:, 1], cmd[:, 2] = vx, vy, wz                   # ：指代所有的并行环境，如果有多个机器狗，都给它们赋予这三个速度
    if "actor" in obs.keys():  # 雷达版观测带历史，不改写；指令从下一步起生效
      obs["actor"][:, 45:48] = cmd                                 # 把速度指令写进本次策略观测
    return policy(obs)

  #ad_label = "左右转(wz)" if args.ad_turn else "左右平移(vy)"
  ad_label = "左右平移(vy)"
  print(
    f"\n[Manual WASD] W/S(↑/↓):前后 | A/D:{ad_label} | Q/E(←/→):左右转 | X/0:急停\n"
    "提示: 请将焦点放在终端窗口按 WASD 控制机器狗。\n"
  )

  # 4. Run viewer cleanly with terminal keyboard listener.    启动仿真界面，用键盘控制机器狗，并在退出时关闭环境
  try:     
    with controller:                # 让键盘监听仿真期间的工作
      if args.viewer == "native":
        viewer_kwargs = {}          # 创建空字典，用来存放创建窗口时额外传入的参数
        if "key_callback" in inspect.signature(NativeMujocoViewer.__init__).parameters:  # 如果有key_callback这个参数，就把controller.handle_glfw_key存进字典
          viewer_kwargs["key_callback"] = controller.handle_glfw_key
        NativeMujocoViewer(env, manual_policy, **viewer_kwargs).run()     # 创建viewer, 然后.run运行    **viewer_kwargs是把字典展开成具名参数
      else:
        ViserPlayViewer(env, manual_policy).run()
  except KeyboardInterrupt:      # 异常处理
    pass
  finally:
    env.close()


if __name__ == "__main__":
  main()