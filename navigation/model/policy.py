"""导航网络（方案 8.3 节）：地图编码器、策略头 + 安全层、critic。"""

from __future__ import annotations

import torch
from rsl_rl.models import CNNModel
from rsl_rl.modules import CNN, MLP
from tensordict import TensorDict
from torch import nn

from perception.mapping import LocalGrid

from .safety import SafetyLayer

RAYS = "nav_rays"


class MapEncoder(nn.Module):
  """[2, 40, 40] 地图 → 特征。单独成类，以后 JEPA 加在这里。

  "3 层卷积 + MLP"来自 [B4 p14]；通道 16、32、32、步长 2 和特征维数为 [自定]。
  """

  output_channels = None  # RSL-RL CNNModel 用它判断输出已展平

  def __init__(self, input_dim, input_channels: int, output_dim: int = 128) -> None:
    super().__init__()
    self.cnn = CNN(
      input_dim, input_channels, (16, 32, 32), kernel_size=3, stride=2, padding="zeros"
    )
    self.mlp = nn.Sequential(nn.Linear(self.cnn.output_dim, output_dim), nn.ELU())
    self.output_dim = output_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.cnn(x))


class NavCritic(CNNModel):
  def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs) -> None:
    maps = [g for g in obs_groups[obs_set] if obs[g].dim() == 4]
    cnns = {g: MapEncoder(tuple(obs[g].shape[2:]), obs[g].shape[1]) for g in maps}
    super().__init__(obs, obs_groups, obs_set, output_dim, cnns=cnns, **kwargs)


class NavActor(NavCritic):
  """地图和状态 → 原始指令、α → 安全层 → 速度指令。"""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    command_low: tuple[float, ...],
    command_high: tuple[float, ...],
    hidden_dims: tuple[int, ...] = (512, 256, 128),
    activation: str = "elu",
    **kwargs,
  ) -> None:
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      **kwargs,
    )
    # 多出的一维是 α 的输出头。
    self.mlp = MLP(self._get_latent_dim(), output_dim + 1, hidden_dims, activation)
    self.safety = SafetyLayer(LocalGrid("cpu").angles)
    self.safety_enabled = True
    """评估用：关闭后直接输出原始指令。"""
    low, high = torch.tensor(command_low), torch.tensor(command_high)
    self.register_buffer("_center", (low + high) / 2.0, persistent=False)
    self.register_buffer("_half", (high - low) / 2.0, persistent=False)
    self.intervention: torch.Tensor | None = None
    """最近一次前向中安全层的修正量 ‖u_safe − u‖² [B]，用于干预损失。"""

  def _get_obs_dim(self, obs, obs_groups, obs_set):
    # 射线只给安全层，不进网络。
    groups = [g for g in obs_groups[obs_set] if g != RAYS]
    return super()._get_obs_dim(obs, {obs_set: groups}, obs_set)

  def forward(
    self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output=False
  ) -> torch.Tensor:
    out = self.mlp(self.get_latent(obs))
    # 用 tanh 把原始指令限制在可执行范围内 [自定]：安全层的修正量有上限，如果原始指令
    # 可以任意大，修正后截断，仍可能朝障碍全速前进。
    raw = self._center + self._half * torch.tanh(out[:, :3])
    command = raw
    if self.safety_enabled:
      alpha = torch.nn.functional.softplus(out[:, 3:])  # [SEA]
      command = self.safety(raw, obs[RAYS], alpha)
    self.intervention = (command - raw).square().sum(dim=-1)
    if stochastic_output:
      self.distribution.update(command)
      return self.distribution.sample()
    return command
