"""录三段 A→B 视频：绕箱子、过台阶、两者混合（方案 8.9 节）。

画面左侧是仿真，右侧是雷达高度图和俯视轨迹。需要能离屏渲染（训练服务器默认用 EGL）。
用法：python navigation/demo.py <导航 model_*.pt> --loco <运控 model_*.pt>
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import navigation  # noqa: E402,F401  设置导入路径

import imageio  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from navigation.evaluate import DEVICE, OUTCOMES, make_env, room_cells  # noqa: E402
from navigation.env.rooms import SIZE  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 名称：（难度级，列）。列的顺序见 rooms_generator_cfg：0~3 平地，4~5 台阶。
SCENES = {"boxes": (6, 0), "stairs": (2, 4), "mixed": (8, 5)}


class Panel:
  """右侧画面：上为雷达高度图，下为俯视轨迹。"""

  def __init__(self, env) -> None:
    self.env, self.track = env, []
    terrain = env.scene.terrain
    level, column = int(terrain.terrain_levels[0]), int(terrain.terrain_types[0])
    shape = np.array(terrain.terrain_origins.shape[:2])
    self.corner = SIZE * (np.array([level, column]) - shape / 2)
    self.figure, (self.near, self.far) = plt.subplots(2, 1, figsize=(4, 8), dpi=100)
    top = room_cells(env, level, column, "top")
    extent = (0, SIZE, 0, SIZE)
    self.far.imshow(top.T, origin="lower", extent=extent, cmap="Greys")
    goal = env.nav.goal_w[0, :2].cpu().numpy() - self.corner
    self.far.plot(*goal, "r*", markersize=14)
    (self.line,) = self.far.plot([], [], "b-")
    self.far.set_title("top view (truth)")
    blank = np.full((40, 40), np.nan)
    self.image = self.near.imshow(blank, extent=(4, -4, -4, 4), vmin=-0.5, vmax=1.0)
    (self.goal,) = self.near.plot([], [], "r*", markersize=14)
    self.near.plot(0, 0, "w^")
    self.near.set_title("lidar height map (blank = unseen)")
    self.near.set_xlim(4, -4)
    self.near.set_ylim(-4, 4)
    self.figure.tight_layout()

  def draw(self) -> np.ndarray:
    term = self.env.action_manager.get_term("velocity")
    height, seen = term.nav_map[0].cpu().numpy()
    self.image.set_data(np.where(seen > 0, height, np.nan))
    x, y = term.nav_goal[0].tolist()
    self.goal.set_data([y], [x])
    xy = self.env.nav.robot.data.root_link_pos_w[0, :2].cpu().numpy()
    self.track.append(xy - self.corner)
    self.line.set_data(*np.array(self.track).T)
    self.figure.canvas.draw()
    return np.asarray(self.figure.canvas.buffer_rgba())[..., :3]


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
  """把左图按最近邻缩放到与右图等高后拼接。"""
  height, width = right.shape[0], round(left.shape[1] * right.shape[0] / left.shape[0])
  width += width % 2
  rows = np.arange(height) * left.shape[0] // height
  cols = np.arange(width) * left.shape[1] // width
  return np.concatenate([left[rows][:, cols], right], axis=1)


@torch.no_grad()
def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--loco", required=True)
  parser.add_argument("--pair", type=int, default=0, help="第几对起点终点，0 ~ 63")
  args = parser.parse_args()

  from navigation.model.load import load_policy

  for name, (level, column) in SCENES.items():
    env = make_env(args.loco, [level], [column], [args.pair], render_mode="rgb_array")
    obs, _ = env.reset()
    actor = load_policy(args.checkpoint, TensorDict(obs, batch_size=[1]), DEVICE)
    panel = Panel(env)
    path = args.checkpoint.parent / f"demo_{name}.mp4"
    outcome = "time_out"
    with imageio.get_writer(path, fps=round(1.0 / env.step_dt)) as video:
      for _ in range(int(env.max_episode_length)):
        video.append_data(side_by_side(env.render(), panel.draw()))
        obs, _, terminated, truncated, _ = env.step(actor(TensorDict(obs, batch_size=[1])))
        if (terminated | truncated).any():
          terms = env.termination_manager
          outcome = next(k for k in OUTCOMES if terms.get_term(k).any())
          break
    plt.close(panel.figure)
    env.close()
    print(f"{name}：{OUTCOMES[outcome]}，{path}")


if __name__ == "__main__":
  main()
