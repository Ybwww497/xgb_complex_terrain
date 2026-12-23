"""把估计器和策略导出为一个模型（方案 6.3 节），TorchScript 和 ONNX 各一份，并核对输出。

用法：python locomotion_controller/export_policy.py <model_*.pt> [--out 目录]
输入：history [1, 6, 45]（最后一帧为当前帧）、heights [1, 187]（(机身高 − 地面高) × 0.2）、
      seen [1, 187]（0 或 1）。输出：actions [1, 12]、velocity [1, 3]。
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "locomotion_controller"), str(ROOT)]

import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from lidar_loco.model import LidarActor  # noqa: E402
from lidar_loco.rl_cfg import lidar_loco_runner_cfg  # noqa: E402


def load_actor(checkpoint: str | Path, device: str = "cpu") -> LidarActor:
  """不搭环境，直接从权重文件恢复模型。"""
  cfg = lidar_loco_runner_cfg()
  obs = TensorDict(
    {"deploy_proprio": torch.zeros(1, 6, 45), "deploy_map": torch.zeros(1, 374)},
    batch_size=[1],
  )
  actor = LidarActor(
    obs,
    cfg.obs_groups,
    "actor",
    12,
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    distribution_cfg=dict(cfg.actor.distribution_cfg),
    estimator_hidden_dims=cfg.actor.estimator_hidden_dims,
  )
  state = torch.load(checkpoint, map_location="cpu", weights_only=False)
  actor.load_state_dict(state["actor_state_dict"])
  return actor.to(device).eval()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()
  out = args.out or args.checkpoint.parent / "exported"
  out.mkdir(parents=True, exist_ok=True)

  actor = load_actor(args.checkpoint)
  module = actor.export_module()
  dummy = (torch.zeros(1, 6, 45), torch.zeros(1, 187), torch.ones(1, 187))
  names = ["history", "heights", "seen"]
  torch.jit.trace(module, dummy).save(str(out / "policy.pt"))
  torch.onnx.export(
    module,
    dummy,
    str(out / "policy.onnx"),
    input_names=names,
    output_names=["actions", "velocity"],
    opset_version=18,
    dynamo=False,
  )

  jit = torch.jit.load(str(out / "policy.pt"))
  onnx = onnxruntime.InferenceSession(
    str(out / "policy.onnx"), providers=["CPUExecutionProvider"]
  )
  worst = 0.0
  for _ in range(100):
    seen = (torch.rand(1, 187) > 0.2).float()
    x = (torch.randn(1, 6, 45), torch.randn(1, 187) * 0.1, seen)
    obs = TensorDict(
      {"deploy_proprio": x[0], "deploy_map": torch.cat(x[1:], -1)}, batch_size=[1]
    )
    with torch.no_grad():
      reference = (actor(obs), actor.estimate_velocity(obs))
      outputs = [jit(*x)]
    outputs.append(onnx.run(None, {k: v.numpy() for k, v in zip(names, x)}))
    for output in outputs:
      for a, b in zip(output, reference):
        worst = max(worst, float(np.abs(np.asarray(a) - b.numpy()).max()))
  assert worst < 1e-3, f"导出模型与训练模型输出不一致，最大相差 {worst}"
  print(f"已导出到 {out}，与训练模型最大相差 {worst:.1e}")


if __name__ == "__main__":
  main()
