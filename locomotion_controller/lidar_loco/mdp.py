"""新运控的观测项和课程项。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import GridPatternCfg
from perception.pipeline import Perception, PerceptionCfg

from .kinematics import foot_drop

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

RAISE = 1.5


@dataclass
class RaisedGridPatternCfg(GridPatternCfg):
  """与 GridPatternCfg 相同的点，但从机身上方 1.5 m 向下打。

  从机身高度向下打时，射线起点会落在高箱子内部，读数像平地一样，critic 看不到墙。
  height_scan 按"机身高度 − 命中点高度"计算，抬高起点不改变数值含义。
  """

  def generate_rays(self, mj_model, device: str):
    offsets, directions = super().generate_rays(mj_model, device)
    offsets[:, 2] += RAISE
    return offsets, directions


class lidar_heights:
  """[可部署] 雷达高度图：机身高度 − 地面高度，187 点，m。负责创建和刷新 Perception。"""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    env.perception = Perception(cfg.params["perception"], env, foot_drop)
    self._perception = env.perception

  def __call__(self, env: ManagerBasedRlEnv, perception: PerceptionCfg) -> torch.Tensor:
    del env, perception
    self._perception.refresh()
    return self._perception.heights

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._perception.reset(env_ids)


def lidar_seen(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[可部署] 187 点是否看到过，1 或 0。"""
  env.perception.refresh()
  return env.perception.seen.float()


def truth_pose_ratio(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  start_iter: int,
  end_iter: int,
  steps_per_iter: int,
) -> torch.Tensor:
  """方案 5.4 节：用真值位姿拼地图的狗占比，从 1 线性降到 0，重置时生效。"""
  del env_ids
  it = env.common_step_counter / steps_per_iter
  ratio = 1.0 - (it - start_iter) / (end_iter - start_iter)
  env.perception.truth_ratio = min(max(ratio, 0.0), 1.0)
  return torch.tensor(env.perception.truth_ratio)


class terrain_type_stats:
  """方案 6.2 节：单独记录某种地形上每局的平均奖励和摔倒率（滑动平均）。"""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
    self._type = names.index(cfg.params["terrain_name"])
    self._stats: dict[str, torch.Tensor] = {}

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, terrain_name: str
  ) -> dict[str, torch.Tensor]:
    del terrain_name
    if env.common_step_counter == 0:
      return {}
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = ids[env.scene.terrain.terrain_types[ids] == self._type]
    if len(ids) > 0:
      new = {
        "episode_reward": sum(
          s[ids] for s in env.reward_manager._episode_sums.values()
        ).mean(),
        "fall_rate": env.reset_terminated[ids].float().mean(),
      }
      weight = min(1.0, len(ids) / 200.0)  # 约 200 局的滑动窗口 [自定]
      for key, value in new.items():
        old = self._stats.get(key, value)
        self._stats[key] = old + weight * (value - old)
    return self._stats
