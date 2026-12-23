"""检查和评估脚本共用：导入路径、按场景搭环境、加载策略。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "locomotion_controller"), str(ROOT)]

import torch  # noqa: E402

from lidar_loco.env_cfgs import lidar_loco_env_cfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.terrains import TerrainGeneratorCfg  # noqa: E402

OLD_CHECKPOINT = ROOT / "locomotion_controller/checkpoints/model_9999.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def terrain_names() -> list[str]:
  return list(lidar_loco_env_cfg().scene.terrain.terrain_generator.sub_terrains)


def make_env(
  terrains: list[str],
  num_envs: int,
  rows: int,
  seed: int = 1,
  rays_per_step: int | None = None,
) -> ManagerBasedRlEnv:
  """评估环境：无推搡、无课程，指令由脚本给定。每种地形一列，每行一个难度。"""
  cfg = lidar_loco_env_cfg()
  cfg.seed = seed
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = 1e6
  cfg.curriculum = {}
  cfg.events.pop("push_robot")
  cfg.observations["deploy_map"].terms["heights"].params["perception"].map_errors = False
  if rays_per_step is not None:
    lidar = next(s for s in cfg.scene.sensors if s.name == "lidar")
    lidar.pattern.rays_per_step = rays_per_step
  gen = cfg.scene.terrain.terrain_generator
  assert isinstance(gen, TerrainGeneratorCfg)
  gen.seed, gen.num_rows = seed, rows
  gen.sub_terrains = {name: gen.sub_terrains[name] for name in terrains}
  for sub in gen.sub_terrains.values():
    sub.proportion = 1.0
  cfg.scene.terrain.max_init_terrain_level = rows - 1
  twist = cfg.commands["twist"]
  twist.resampling_time_range = (1e9, 1e9)
  twist.rel_standing_envs = twist.rel_heading_envs = twist.rel_forward_envs = 0.0
  twist.heading_command, twist.ranges.heading = False, None
  twist.ranges.lin_vel_x = twist.ranges.lin_vel_y = twist.ranges.ang_vel_z = (0.0, 0.0)
  return ManagerBasedRlEnv(cfg, device=DEVICE)


def set_command(env: ManagerBasedRlEnv, command: torch.Tensor) -> None:
  env.command_manager.get_term("twist").vel_command_b[:] = command


class OldPolicy:
  """旧运控 model_9999 的 235 维输入：
  线速度 3、角速度 3、重力 3、关节角 12、关节速度 12、上次动作 12、指令 3、高度 187。
  """

  def __init__(self, checkpoint=OLD_CHECKPOINT) -> None:
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
    actor = state["actor_state_dict"]
    self.mean = actor["obs_normalizer._mean"]
    self.std = actor["obs_normalizer._std"] + 1e-2  # RSL-RL EmpiricalNormalization.eps
    self.layers = [
      (actor[f"mlp.{i}.weight"], actor[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)
    ]

  def __call__(self, proprio, velocity, heights) -> torch.Tensor:
    ang_grav, command, joints = proprio[:, :6], proprio[:, 6:9], proprio[:, 9:]
    x = torch.cat([velocity, ang_grav, joints, command, heights * 0.2], dim=-1)
    x = (x - self.mean) / self.std
    for i, (weight, bias) in enumerate(self.layers):
      x = x @ weight.T + bias
      if i < 3:
        x = torch.nn.functional.elu(x)
    return x


def truth_heights(env: ManagerBasedRlEnv, sensor: str) -> torch.Tensor:
  """真值高度图，m。未命中按 5 m 处理，与 mjlab height_scan 一致。"""
  data = env.scene[sensor].data
  height = data.pos_w[:, 2:3] - data.hit_pos_w[..., 2]
  return torch.where(data.distances < 0, 5.0, height)
