"""训练导航。--loco 是冻结的运控权重，其余参数原样交给 mjlab 的训练脚本。

用法：python navigation/train.py --loco <运控 model_*.pt> [--env.scene.num-envs 2048 ...]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import navigation  # noqa: E402

if __name__ == "__main__":
  parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
  parser.add_argument("--loco", required=True)
  args, rest = parser.parse_known_args()
  navigation.register(args.loco)

  from mjlab.scripts.train import main

  sys.argv = [sys.argv[0], navigation.TASK_ID, "--agent.logger", "tensorboard", *rest]
  main()
