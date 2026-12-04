# 把目录里其他几个python文件注册成任务ID（把XGB机器人的复杂地形速度控制任务注册到mjlab中）
"""Registers the XGB rough-terrain velocity task with mjlab's task registry."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import xgb_rough_env_cfg
from .rl_cfg import xgb_ppo_runner_cfg

TASK_ID = "Mjlab-Velocity-Rough-XGB"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=xgb_rough_env_cfg(),
  play_env_cfg=xgb_rough_env_cfg(play=True),
  rl_cfg=xgb_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
