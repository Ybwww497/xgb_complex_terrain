"""PPO 参数沿用 [现有] 配置（xgb_ct/rl_cfg.py），只换模型、算法类和观测分组。"""

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from xgb_ct.rl_cfg import xgb_ppo_runner_cfg

NUM_STEPS_PER_ENV = xgb_ppo_runner_cfg().num_steps_per_env


@dataclass
class LidarActorCfg(RslRlModelCfg):
  estimator_hidden_dims: tuple[int, ...] = (128, 64)  # [HIM]
  class_name: str = "lidar_loco.model:LidarActor"


@dataclass
class EstimatorPpoCfg(RslRlPpoAlgorithmCfg):
  estimator_learning_rate: float = 1e-3  # [HIM]
  class_name: str = "lidar_loco.ppo:EstimatorPPO"


def lidar_loco_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = xgb_ppo_runner_cfg()

  def fields(old) -> dict:
    return {k: v for k, v in vars(old).items() if k != "class_name"}

  cfg.actor = LidarActorCfg(**fields(cfg.actor))
  cfg.algorithm = EstimatorPpoCfg(**fields(cfg.algorithm))
  # actor 只能使用 deploy_ 开头的可部署观测。
  cfg.obs_groups = {
    "actor": ("deploy_proprio", "deploy_map"),
    "critic": ("privileged",),
  }
  cfg.experiment_name = "xgb_lidar_loco"
  return cfg
