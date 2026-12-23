"""新运控：雷达高度图 + 速度估计器。注册任务 Mjlab-Velocity-Lidar-XGB。"""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import lidar_loco_env_cfg
from .rl_cfg import lidar_loco_runner_cfg
from .runner import LidarLocoRunner

TASK_ID = "Mjlab-Velocity-Lidar-XGB"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=lidar_loco_env_cfg(),
  play_env_cfg=lidar_loco_env_cfg(play=True),
  rl_cfg=lidar_loco_runner_cfg(),
  runner_cls=LidarLocoRunner,
)
