"""不启动训练，直接从权重文件恢复导航策略，供评估和演示使用。"""

from dataclasses import asdict

import torch

from navigation.rl_cfg import nav_runner_cfg

from .policy import NavActor


def load_policy(checkpoint, obs, device: str) -> NavActor:
  cfg = nav_runner_cfg()
  model = {k: v for k, v in asdict(cfg.actor).items() if v is not None}
  for key in ("class_name", "rnn_hidden_dim", "rnn_num_layers"):
    model.pop(key)
  groups = {"actor": list(cfg.obs_groups["actor"])}
  actor = NavActor(obs, groups, "actor", 3, **model)
  state = torch.load(checkpoint, map_location="cpu", weights_only=False)
  actor.load_state_dict(state["actor_state_dict"])
  return actor.to(device).eval()
