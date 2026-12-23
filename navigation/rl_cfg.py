"""导航的 PPO 参数（方案 8.8 节）。没注明的沿用 [现有] 运控配置。"""

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from xgb_ct.rl_cfg import xgb_ppo_runner_cfg

from .env.action import NavActionCfg


@dataclass
class NavActorCfg(RslRlModelCfg):
  command_low: tuple[float, ...] = NavActionCfg.low
  command_high: tuple[float, ...] = NavActionCfg.high
  class_name: str = "navigation.model.policy:NavActor"


def nav_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = xgb_ppo_runner_cfg()

  def fields(old) -> dict:
    return {k: v for k, v in vars(old).items() if k != "class_name"}

  cfg.actor = NavActorCfg(**fields(cfg.actor))
  cfg.critic = RslRlModelCfg(
    **fields(cfg.critic), class_name="navigation.model.policy:NavCritic"
  )
  cfg.algorithm = RslRlPpoAlgorithmCfg(
    **{**fields(cfg.algorithm), "entropy_coef": 0.003},  # [SEA]
    class_name="navigation.model.ppo:NavPPO",
  )
  cfg.obs_groups = {
    "actor": ("nav_map", "nav_state", "nav_rays"),
    "critic": ("true_map", "true_state"),
  }
  cfg.experiment_name = "xgb_navigation"
  cfg.max_iterations = 2000  # [SEA]
  return cfg
