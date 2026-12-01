# X2 Mjlab (Agibot X2Ultra 31-DoF)

基于 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo-Warp GPU 物理仿真 + RSL-RL）的 **Agibot X2Ultra 31-DoF** 人形机器人强化学习训练仓库，由 `unitree_rl_mjlab` 改造而来，内置两个核心任务：

- **`X2Ultra-Walk`**：参考 Unitree G1 `mjlab` 平地行走任务设计的 31-DoF 速度跟踪任务。
- **`X2Ultra-DreamWaQ`**：移植自 `G1DWAQ_Lab` 的 31-DoF 崎岖地形盲走任务（$\beta$-VAE Context Encoder + `DWAQPPO`）。

---

## 环境激活

本仓库 `.venv` 复用本机 `mjlab v1.6.1` / `MuJoCo 3.11` / `RSL-RL 5.4.2` / `PyTorch 2.9+cu128` 环境：

```bash
cd /home/suzumiyaharuhi/Desktop/x2_mjlab
source .venv/bin/activate
```

查看已注册任务：

```bash
python scripts/list_envs.py
```

---

## 任务概览

| 特性 | `X2Ultra-Walk` | `X2Ultra-DreamWaQ` |
|---|---|---|
| **配置文件** | `src/tasks/x2_ultra/walk_env_cfg.py` | `src/tasks/x2_ultra/dwaq_env_cfg.py` |
| **地形** | 平地 (`plane`) | 课程崎岖地形 (`ROUGH_TERRAINS_CFG`) |
| **控制自由度** | 31-DoF 全身控制 | 31-DoF 全身控制 |
| **策略频率** | 50 Hz (`dt=0.005`, `decimation=4`) | 50 Hz (`dt=0.005`, `decimation=4`) |
| **Action Scale** | 分关节 `0.25 * effort_limit / stiffness`，**手腕关节统一为 `0.05`** | 其余关节 `0.25`，**手腕关节统一为 `0.05`** |
| **Actor 观测** | 104D（角速度、重力、指令、2D 相位、带偏置关节位置、关节速度、上一步动作），开启观测归一化 | 106D 单帧本体感觉 + 5 帧历史 `obs_hist` (530D) 输入 $\beta$-VAE Context Encoder（3D 速度估计 + 16D 隐变量） |
| **Critic 观测** | 119D（含线速度、脚部高度/腾空时间/接触/接触力） | 317D（含线速度、脚部位置/速度/接触/接触力、根部高度、187 点高度扫描） |
| **算法与 Runner** | 标准 PPO (`VelocityOnPolicyRunner`) | DreamWaQ PPO + $\beta$-VAE (`DWAQOnPolicyRunner`) |
| **ONNX 导出** | 自动导出 `policy.onnx` | 自动导出双输入 (`obs`, `obs_hist`) `policy.onnx` |

### 共享机器人与域随机化配置

- **基础 PD 参数**（`src/assets/robots/x2_ultra/x2_ultra_constants.py`）：
  - 髋/膝：`kp=200, kd=8`（`hip_yaw`: `150/6`），`effort_limit=120`
  - 踝：`kp=60, kd=5`，`effort_limit=36/24`
  - 腰：`kp=200/100, kd=8/5`，`effort_limit=120/48`
  - 手臂：`kp=40, kd=2`；头部：`kp=10, kd=1`；`armature=0.01`
- **Action Scale（手腕覆盖）**：
  - 两个任务均将全部手腕关节（`.*_wrist_yaw_joint`、`.*_wrist_pitch_joint`、`.*_wrist_roll_joint`）的 Action Scale 设为 **`0.05`**。
- **域随机化（两任务统一）**：
  - **已取消 PD 增益域随机化**（不使用 `dr.pd_gains`）。
  - **启用 `encoder_bias`**：启动时随机化编码器零偏 `(-0.015, 0.015)` rad，并作用于 Actor 的 `joint_pos_rel(biased=True)` 观测。
  - **启用 `base_com`**：启动时随机化 `torso_link` 质心偏移 `±0.05 m`（x/y/z）。
  - 同时保留足底摩擦随机化（`foot_friction`）与周期性外力推搡（`push_robot`）。

---

## 训练与播放

### 训练

```bash
# 1. X2Ultra 平地行走
python scripts/train.py X2Ultra-Walk --env.scene.num-envs=1024

# 2. X2Ultra DreamWaQ 崎岖地形盲走
python scripts/train.py X2Ultra-DreamWaQ --env.scene.num-envs=1024
```

查看 TensorBoard 曲线：

```bash
tensorboard --logdir logs/rsl_rl
```

### 播放验证

```bash
# 播放 X2Ultra-Walk
python scripts/play.py X2Ultra-Walk \
  --checkpoint_file=logs/rsl_rl/x2ultra_walk/<run_dir>/model_xxx.pt

# 播放 X2Ultra-DreamWaQ
python scripts/play.py X2Ultra-DreamWaQ \
  --checkpoint_file=logs/rsl_rl/x2ultra_dreamwaq/<run_dir>/model_xxx.pt
```
