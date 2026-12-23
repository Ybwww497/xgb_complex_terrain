# MATRiX XGB 四足机器人复杂地形速度跟踪

本项目用 mjlab 和 PPO 训练 XGB 在台阶、斜坡和起伏地面上跟踪目标速度。策略读取机身与关节状态、速度指令以及 187 点地形高度图，输出 12 个关节的位置控制动作。仓库包含机器人模型和训练好的策略，可直接在 MuJoCo 中回放，也可以从头训练。

| 目的 | 入口 |
| --- | --- |
| 查看训练好的步态 | `locomotion_controller/play.py`，加载 `locomotion_controller/checkpoints/model_9999.pt` |
| 用键盘给定目标速度 | `locomotion_controller/play_manual.py`，默认使用 MuJoCo 原生窗口 |
| 训练新策略 | `bash locomotion_controller/run_train.sh`，任务 ID 为 `Mjlab-Velocity-Rough-XGB` |
| 检查模型装配与足端接触 | `locomotion_controller/checks/check_model.py` |

## 下载和安装

以下命令适用于 Linux x86_64 训练机。实验使用 Python 3.13、NVIDIA GPU 和 CUDA 13.0 版 PyTorch。先用 `nvidia-smi` 确认系统能识别显卡，并确认驱动支持 CUDA 13.0。准备好 Git 和 uv（本实验使用 uv 0.13.6）。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

克隆本仓库，进入项目根目录（包含 `README.md` 和 `locomotion_controller/`）。本文所有命令都在根目录执行。

训练入口和任务配置依赖 mjlab。首次安装时，下载实验使用的源码提交，将仓库自带的依赖锁文件复制到 mjlab 目录，然后用 uv 创建训练环境。

```bash
git clone https://github.com/mujocolab/mjlab.git .mjlab
git -C .mjlab checkout --detach 8bb2bc9e187797689ec82c78c35019afd2fd0376
cp env/uv.lock .mjlab/uv.lock
uv python install 3.13
uv sync --project .mjlab --python 3.13 --locked --no-dev --extra cu130
```

uv 会将 mjlab、PyTorch、MuJoCo、MuJoCo Warp 和 RSL-RL 等依赖装入 `.mjlab/.venv/`。`env/reference.freeze.txt` 是原机器的环境快照，其中含有本地路径，复现环境时请使用上面的锁文件命令。

## 验证安装

```bash
.mjlab/.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "PyTorch 无法访问 CUDA"; print(torch.__version__, torch.cuda.get_device_name(0))'
.mjlab/.venv/bin/python locomotion_controller/checks/check_model.py
```

第一条命令应打印 PyTorch 版本和显卡名称。第二条会加载仓库内的 XGB 模型，打印关节、执行器、站立高度和接触信息。XML、网格和清单均在 `locomotion_controller/xgb_ct/assets/`，只有重新生成这些资产时才需要 MATRiX 的 `UeSim/Content/model/xgb/` 源目录。

## 训练

```bash
bash locomotion_controller/run_train.sh
```

默认并行运行 4096 个环境，每个环境每轮采样 24 步，最多训练 10000 轮，每 50 轮保存一次权重。日志和权重写入 `logs/rsl_rl/xgb_complex_terrain/<运行时间>/`。首次检查训练流程或显存有限时，可以减少环境数和迭代数。

```bash
bash locomotion_controller/run_train.sh --env.scene.num-envs 64 --agent.max-iterations 2
```

## 回放预训练策略

以下命令使用仓库随附的最后一次迭代权重回放。也可以将权重路径换成自己训练生成的 `model_*.pt`。

```bash
.mjlab/.venv/bin/python locomotion_controller/play.py Mjlab-Velocity-Rough-XGB \
  --checkpoint-file locomotion_controller/checkpoints/model_9999.pt
```

### 手动控制机器狗

运行以下命令，在仿真中用键盘控制机器狗。

```bash
.mjlab/.venv/bin/python locomotion_controller/play_manual.py --checkpoint-file locomotion_controller/checkpoints/model_9999.pt
```

点击启动脚本的终端窗口，让它接收按键。每按一次键就调整一次目标速度，松开后保持当前指令。`W/S` 控制前进和后退，`A/D` 控制左右平移，`Q/E` 控制左右转向。按 `X` 或 `0` 将目标速度清零。使用浏览器查看仿真时，在命令末尾加上 `--viewer viser`，仍在终端输入按键。

## 雷达版运控（进行中，分支 `lidar-nav`）

新任务 `Mjlab-Velocity-Lidar-XGB`。策略不再使用真值线速度和真值高度图，改用虚拟雷达（Livox Mid-360，俯仰 30°）建的高度图，以及由最近 6 帧本体数据估计的线速度。它从零训练，不加载 `model_9999.pt`。

```
雷达点云 + 速度推算定位 → 12×12 m 滚动高度图 → 脚下 187 点 ×（高度、是否看到过）─┐
6 帧本体数据（6×45）→ 速度估计器 → 线速度 3 ─────────────────────────────┴→ 策略（422 维）→ 12 个关节
```

按顺序执行，前一步通过再做下一步：

```bash
# 1. 快速检查：观测维度、运动学、187 点顺序、速度推算
.mjlab/.venv/bin/python locomotion_controller/checks/check_lidar_loco.py
# 2. 建图误差、覆盖率和图片，结果在 logs/mapping_check/
.mjlab/.venv/bin/python locomotion_controller/checks/check_mapping.py
# 3. 测速和显存：4096/2048 环境 × 2000/1000 射线每帧
.mjlab/.venv/bin/python locomotion_controller/checks/benchmark.py
# 4. 试跑 200 轮
XGB_TASK=Mjlab-Velocity-Lidar-XGB bash locomotion_controller/run_train.sh --agent.max-iterations 200
# 5. 正式训练 10000 轮
XGB_TASK=Mjlab-Velocity-Lidar-XGB bash locomotion_controller/run_train.sh
# 6. 验收：旧运控与新运控对比；导出 TorchScript 和 ONNX
.mjlab/.venv/bin/python locomotion_controller/evaluate.py logs/rsl_rl/xgb_lidar_loco/<运行时间>/model_9999.pt
.mjlab/.venv/bin/python locomotion_controller/export_policy.py logs/rsl_rl/xgb_lidar_loco/<运行时间>/model_9999.pt
```

环境数用 `--env.scene.num-envs 2048` 修改；每个控制步的射线数在 `perception/lidar.py` 的 `rays_per_step` 修改，一帧为它的 5 倍。

训练曲线重点看：`Mean estimator_mse loss`（估计速度的均方误差）、`Curriculum/truth_pose_ratio`（用真值位姿帮忙拼地图的狗占比，3000 ~ 5000 轮从 1 降到 0）、`Curriculum/sparse_obstacles/*`（高障碍地形上的奖励和摔倒率）。**第 5000 轮以后的权重才可用于验收。**

已知简化：
- 雷达只扫地形，不会扫到狗自己的腿。为此新任务把狗的碰撞体移到几何组 3，接触不受影响。
- 雷达看不到身后和脚边。后退、侧移、原地转弯时脚下大多是没看到的区域，运控靠"是否看到过"通道学会盲走。
- critic 的真值高度图从机身上方 1.5 m 向下打，否则射线起点会落在高箱子内部，看不到墙。

| 目录 | 内容 |
|---|---|
| `perception/` | 虚拟雷达、速度推算、高度图，运控和导航共用 |
| `locomotion_controller/lidar_loco/` | 新运控的环境、模型、PPO |
| `locomotion_controller/xgb_ct/` | 原有任务和机器人模型 |
| `navigation/env/` | 导航的场景、动作、观测、奖励、终止条件 |
| `navigation/model/` | 地图编码器、策略、安全层、PPO |

## 导航（进行中，分支 `lidar-nav`）

任务 `Mjlab-Navigation-XGB`。给定终点相对位置，导航网络每 0.1 s 输出一次速度指令 (vx, vy, wz)，交给冻结的雷达版运控执行。地图、线速度和位置都来自雷达与速度推算，仿真真值只用于奖励、终止判定和 critic。

```
8×8 m 局部地图（2×40×40）→ 3 层卷积 + MLP ─┐
10 帧状态（重力、角速度、估计速度、上次指令、终点）┴→ MLP → 原始指令、α → 安全层 → 平滑 → 截断 → 限制后退 → 运控
雷达高度图 → 360° 共 60 条射线 ────────────────────────────────┘
```

```bash
# 1. 检查环境和安全层。不需要新运控：不给 --loco 时用旧运控代替
.mjlab/.venv/bin/python navigation/checks/check_navigation.py
# 2. 新运控验收通过后，用它再检查一遍
.mjlab/.venv/bin/python navigation/checks/check_navigation.py --loco <运控 model_9999.pt>
# 3. 试跑：先 64 个环境，再 2048 个环境 100 轮，估算时长和显存
.mjlab/.venv/bin/python navigation/train.py --loco <运控 model_9999.pt> --env.scene.num-envs 64 --agent.max-iterations 5
.mjlab/.venv/bin/python navigation/train.py --loco <运控 model_9999.pt> --agent.max-iterations 100
# 4. 正式训练 2000 轮
.mjlab/.venv/bin/python navigation/train.py --loco <运控 model_9999.pt>
# 5. 验收：四种方法对比；录三段视频
.mjlab/.venv/bin/python navigation/evaluate.py logs/rsl_rl/xgb_navigation/<运行时间>/model_1999.pt --loco <运控 model_9999.pt>
.mjlab/.venv/bin/python navigation/demo.py logs/rsl_rl/xgb_navigation/<运行时间>/model_1999.pt --loco <运控 model_9999.pt>
```

场景是 10 × 10 m 的房间，10 级难度 × 10 列（平地 4、台阶 2、斜坡 2、起伏 2），障碍高 0.4 ~ 1.0 m，起点到终点保证有 ≥ 1.0 m 宽的通道，且直线上必有障碍。

**安全层与 SEA-Nav 的不同**（思路来自其 `ExactLSECBFLayer`，代码重写）：
- 分母用 `1e-3`，不用 `+1`。`‖Lg_h‖` 约为 1，`+1` 会使修正量减半：以 1 m/s 正对墙、离墙 0.43 m 时仍剩 0.54 m/s，改后为 0。
- 修正量上限 1.5 m/s，防止窄通道中间两侧抵消时修正量突然变大。
- 射线方向与实际射线一致（360°、每 6° 一条），不使用默认的 ±90°。
- 原始指令先用 tanh 限制在可执行范围内，否则有上限的修正拦不住过大的指令。

已知限制：
- 雷达看不到身后，安全层躲不开没看到的障碍。因此最大后退速度 = 0.5 m/s × 身后 0.8 m 内看到过的比例：没看清就先转身，走过的路可以原路退回。侧移没有这条限制，刚开局时侧面仍可能漏看。
- 安全层假设指令立即生效，只是辅助，不保证绝对不撞。

## 相对平地实验的变化

| 项目 | 平地 | 本实验 |
|---|---|---|
| 地形 | plane | mjlab `ROUGH_TERRAINS_CFG`：平地 20%、上/下金字塔台阶 40%（0–0.1 m）、上/下斜坡 20%、随机起伏 10%、波浪 10%；10×20 块，每块 8 m |
| 地形课程 | 无 | `terrain_levels`，初始最高 5 级 |
| actor 观测 | 48 维 | 235 维 = 48 + 高度图 187 |
| critic 观测 | — | 259 维 |
| 碰撞惩罚 | 无 | `*_KNEE_collision` 触地、`base_collision` 触地、自碰撞，各 −0.1 |
| 终止 | 倾斜 > 70° | `*_HIP_collision`（大腿）触地、越出地形边界、超时 |
| upright 奖励 | 世界竖直 | 参考地形法向 |
| 仿真 | ccd 50、maxmatch 64 | ccd 500、maxmatch 500 |

奖励权重、命令与速度课程、域随机化、推搡、PPO 参数与平地实验相同。平地 checkpoint 观测维度不同，不能续训。

## 高度图（部署对齐用）

- 传感器 `terrain_scan`：从 `base_link` 向下打射线，网格 1.6 m（前后 x）× 1.0 m（左右 y），分辨率 0.1 m，共 17×11 = 187 点，网格只跟随机身 yaw，不随 roll/pitch 倾斜。
- 观测值 = 射线命中距离 ÷ 5.0（`max_distance`），训练时 actor 加 ±0.1 均匀噪声。
- 点的排列顺序以 mjlab `GridPatternCfg` 为准，部署端的深度相机/建图输出需要按同样的顺序和量纲生成。

## 核心文件

以下路径都在 `locomotion_controller/` 下。

- `prepare_assets.py`：从 `UeSim/Content/model/xgb` 复制官方模型到 `xgb_ct/assets`，添加足端站点和 IMU。生成结果与平地实验一致。
- `xgb_ct/xgb_constants.py`：XGB 机器人配置，与平地实验相同。
- `xgb_ct/env_cfgs.py`：`xgb_rough_env_cfg()`。
- `xgb_ct/rl_cfg.py`：PPO 配置，`experiment_name="xgb_complex_terrain"`，10000 次迭代，种子 42。
- `train.py` / `play.py`：注册任务 `Mjlab-Velocity-Rough-XGB` 后调用 mjlab 自带脚本。
- `checks/check_model.py`：静态检查。
