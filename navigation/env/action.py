"""导航动作：速度指令 (vx, vy, wz) → 冻结的运控 → 12 个关节（方案 8.5 节）。

一个导航步 0.1 s = 5 个运控步 = 20 个物理步。mjlab 只在每个环境步末尾刷新一次传感器，
所以这里在其余 4 个运控步之前自己刷新，让运控看到的数据与它训练时一样新。
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

import torch
from tensordict import TensorDict

from export_policy import load_actor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

LOCO_STEPS = 5
LOCO_GROUPS = ("deploy_proprio", "deploy_map")
# 雷达 5 次扫描凑成一帧。让每帧恰好在第 2 个运控步后凑满，即观测前 0.06 s。
FRAME_READY = 2

Locomotion = Callable[[TensorDict], tuple[torch.Tensor, torch.Tensor]]


@dataclass(kw_only=True)
class NavActionCfg(ActionTermCfg):
  entity_name: str = "robot"
  joint_pos: JointPositionActionCfg
  """运控的关节动作配置，原样使用运控训练时的。"""
  checkpoint: str = ""
  """运控权重 model_*.pt。"""
  low: tuple[float, float, float] = (-0.5, -0.5, -0.7)  # 方案 8.5 节
  high: tuple[float, float, float] = (1.0, 0.5, 0.7)
  smoothing: float = 0.5  # 新指令的权重 [SEA go2_pos_config.py:alpha]

  def build(self, env: ManagerBasedRlEnv) -> NavAction:
    return NavAction(self, env)


class NavAction(ActionTerm):
  cfg: NavActionCfg

  def __init__(self, cfg: NavActionCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.joints = cfg.joint_pos.build(env)
    self.locomotion: Locomotion | None = None
    """输入运控观测，返回（关节动作，估计线速度）。检查脚本可以换成别的运控。"""
    if cfg.checkpoint:
      actor = load_actor(cfg.checkpoint, env.device).requires_grad_(False)
      self.locomotion = lambda obs: (actor(obs), actor.estimate_velocity(obs))
    n, device = env.num_envs, env.device
    self._raw = torch.zeros(n, 3, device=device)
    self.command = torch.zeros(n, 3, device=device)
    """平滑、截断后交给运控的速度指令。"""
    self.velocity = torch.zeros(n, 3, device=device)
    """运控最近一次估计的线速度。"""
    self._low = torch.tensor(cfg.low, device=device)
    self._high = torch.tensor(cfg.high, device=device)
    self.limit_reverse = torch.ones(n, dtype=torch.bool, device=device)
    """是否按身后看清的比例限制后退。检查和评估时可以关掉。"""
    self.reverse_limited = torch.zeros(n, dtype=torch.bool, device=device)
    """本步的后退速度是否被限制了。"""
    self._substep = 0
    self._obs: TensorDict | None = None
    # 导航的感知快照：地图、射线、身后看清的比例、终点相对位置。
    self.nav_map = torch.zeros(n, 2, 40, 40, device=device)
    self.nav_rays = torch.zeros(n, 60, device=device)
    self.rear_seen = torch.zeros(n, device=device)
    self.nav_goal = torch.zeros(n, 2, device=device)

  @property
  def action_dim(self) -> int:
    return 3

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._raw[ids] = self.command[ids] = self.velocity[ids] = 0.0
    self.joints.reset(env_ids)

  def process_actions(self, actions: torch.Tensor) -> None:
    # 网络输出（已过安全层）→ 平滑 → 截断 → 限制后退。
    self._raw[:] = actions
    alpha = self.cfg.smoothing
    command = alpha * actions + (1.0 - alpha) * self.command
    command = command.clamp(self._low, self._high)
    # 雷达看不到身后，安全层躲不开没看到的障碍。因此身后看清多少，就允许退多快。[自定]
    slowest = self._low[0] * self.rear_seen
    self.reverse_limited = self.limit_reverse & (command[:, 0] < slowest - 1e-3)
    command[:, 0] = torch.where(self.reverse_limited, slowest, command[:, 0])
    self.command[:] = command
    self._substep = 0
    obs = {name: self._env.obs_buf[name].clone() for name in LOCO_GROUPS}
    # 运控训练时，新指令出现在当前帧的观测里；这里的当前帧在新指令之前算好，需补写。
    manager = self._env.observation_manager
    buffer = manager._group_obs_term_history_buffer["deploy_proprio"]["command"]
    buffer._buffer[buffer._pointer] = self.command
    obs["deploy_proprio"][:, -1, 6:9] = self.command
    self._obs = TensorDict(obs, batch_size=[self.num_envs])
    self._snapshot_at = FRAME_READY + random.randint(0, 1)
    # 对齐扫描进度。只在启动或额外调用过 env.reset() 后才需要调整。
    lidar = self._env.perception.lidar
    sweeps = lidar.cfg.pattern.sweeps
    lidar.scan_id += (sweeps - FRAME_READY - lidar.scan_id) % sweeps

  def apply_actions(self) -> None:
    if self._substep % (self._env.cfg.decimation // LOCO_STEPS) == 0:
      if self._substep > 0:
        self._refresh_loco_obs()
        # 感知延迟：导航看到的是 0.04 或 0.06 s 前的快照。[SEA compute_observations]
        if self._substep * LOCO_STEPS // self._env.cfg.decimation == self._snapshot_at:
          self.snapshot()
      assert self.locomotion is not None, "没有指定运控权重"
      with torch.no_grad():
        joint_action, velocity = self.locomotion(self._obs)
      self.velocity[:] = velocity
      self._env.perception.set_velocity(velocity)
      self.joints.process_actions(joint_action)
    self.joints.apply_actions()
    self._substep += 1

  def _refresh_loco_obs(self) -> None:
    """与 ManagerBasedRlEnv.step 末尾的顺序相同：forward → sense → 观测。"""
    env = self._env
    env.sim.forward()
    env.sim.sense()
    for name in LOCO_GROUPS:
      self._obs[name] = env.observation_manager.compute_group(name, update_history=True)

  def snapshot(self, mask: torch.Tensor | None = None) -> None:
    """保存导航要用的地图、射线和终点位置。终点位置由速度推算得到。"""
    p = self._env.perception
    nav_map, rays, rear = p.local_view()
    d = p.to_start_frame(self._env.nav.goal_w[:, :2]) - p.loc.pos[:, :2]
    c, s = torch.cos(p.loc.yaw), torch.sin(p.loc.yaw)
    goal = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], dim=-1)
    if mask is None:
      self.nav_map, self.nav_rays, self.nav_goal = nav_map, rays, goal
      self.rear_seen = rear
    else:
      self.nav_map = torch.where(mask.view(-1, 1, 1, 1), nav_map, self.nav_map)
      self.nav_rays = torch.where(mask.unsqueeze(-1), rays, self.nav_rays)
      self.rear_seen = torch.where(mask, rear, self.rear_seen)
      self.nav_goal = torch.where(mask.unsqueeze(-1), goal, self.nav_goal)
