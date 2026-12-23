from __future__ import annotations

from collections.abc import Callable

import torch

from mjlab.rl import MjlabOnPolicyRunner


class ClosedLoopPolicy:
  """推理用：输出动作的同时，把估计速度交给定位模块。"""

  def __init__(self, model, sink: Callable[[torch.Tensor], None]) -> None:
    self.model, self._sink = model, sink

  def __call__(self, obs) -> torch.Tensor:
    self._sink(self.model.estimate_velocity(obs))
    return self.model(obs)


class LidarLocoRunner(MjlabOnPolicyRunner):
  """只保存 .pt 权重；导出 TorchScript 和 ONNX 用 export_policy.py。"""

  def __init__(self, env, train_cfg, log_dir=None, device="cpu") -> None:
    super().__init__(env, train_cfg, log_dir, device)
    self._sink = env.unwrapped.perception.set_velocity
    self.alg.velocity_sink = self._sink

  def get_inference_policy(self, device: str | None = None) -> ClosedLoopPolicy:
    return ClosedLoopPolicy(super().get_inference_policy(device), self._sink)
