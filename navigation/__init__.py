"""导航：雷达局部地图 + 安全层的 RL 策略，输出速度指令给冻结的运控。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 运控包按顶层名字导入（xgb_ct、lidar_loco、export_policy）。
for path in (str(ROOT), str(ROOT / "locomotion_controller")):
  if path not in sys.path:
    sys.path.insert(0, path)

TASK_ID = "Mjlab-Navigation-XGB"
MIN_LOCO_ITERATION = 5000


def register(loco_checkpoint: str) -> None:
  """注册导航任务，运控使用 loco_checkpoint 并冻结。"""
  import torch
  from mjlab.tasks.registry import register_mjlab_task

  from .env.env_cfg import nav_env_cfg
  from .rl_cfg import nav_runner_cfg

  iteration = torch.load(loco_checkpoint, map_location="cpu", weights_only=False)["iter"]
  if iteration < MIN_LOCO_ITERATION:
    print(
      f"[警告] 运控权重只训练到第 {iteration} 轮，那时拼地图还在使用真值位姿。"
      f"正式训练导航请用第 {MIN_LOCO_ITERATION} 轮以后、且通过验收的权重。"
    )
  cfg = nav_env_cfg(loco_checkpoint)
  register_mjlab_task(TASK_ID, env_cfg=cfg, play_env_cfg=cfg, rl_cfg=nav_runner_cfg())
