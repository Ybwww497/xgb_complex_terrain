# 注册XGB任务，调用mjlab的训练入口
"""Train XGB rough-terrain walking with mjlab's own train script.

Usage: python train.py Mjlab-Velocity-Rough-XGB [mjlab train options]
"""

import sys                             
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))                  # 把train.py所在的目录放到模块搜索路径的最前面，让Python优先从这里寻找要导入的模块

import xgb_ct  # noqa: E402,F401  (registers Mjlab-Velocity-Rough-XGB)    # 导入一个包时，Python会执行它的__init__.py，因此这里会执行xgb_ct/__init__.py     注册XGB任务
from mjlab.scripts.train import main  # noqa: E402                        # 调用mjlab的main()函数

if __name__ == "__main__":
  main()