# PIHRL_Rocket

中文 | [English](#english)

## 项目简介

本仓库是一个精简版 PI-HRL 六自由度火箭垂直着陆项目，用于 Strategy A 的复现评估、继续训练、Monte Carlo 稳定性实验、加扰动鲁棒性实验和横风实验。

核心控制链路为：

```text
u_base -> u_res -> u_cmd = clip(u_base + u_res, -1, 1) -> u_actual -> 6-DoF dynamics
```

`u_base` 来自物理引导律，`u_res` 来自强化学习残差策略，动力学积分只使用经过执行机构约束后的 `u_actual`。总体策略不是单独的一个模型，而是按 `horizontal -> vertical` 拼接运行。

## Strategy A 模型组成

本仓库只保留 Strategy A 需要的最小模型包：

| 文件 | 作用 |
| --- | --- |
| `store/best/strategy_a/overall_strategy_a.json` | 总策略元数据，记录横向/垂直模型和配置路径。 |
| `store/best/strategy_a/horizontal_strategy_a_sac.zip` | stage1/horizontal 横向接近策略，SAC。 |
| `store/best/strategy_a/vertical_strategy_a_ppo.zip` | stage0/vertical 垂直着陆策略，PPO。 |
| `store/best/strategy_a/horizontal_env_config.yaml` | 横向策略对应评估配置。 |
| `store/best/strategy_a/vertical_env_config.yaml` | 垂直策略对应评估配置。 |
| `store/best/strategy_a/reference_metrics.json` | Strategy A 参考案例元数据，包括 nominal/crosswind 单例种子与分阶段 MC 参考指标。 |

`store/datasets/stage0_initial_samples/` 保留少量 stage1 成功末端样本，用于 stage0 垂直训练和复现实验继承初始状态与初始动作。

## 项目结构与功能分支

```text
agent/                  训练分支：SAC/PPO 构建、pipeline、checkpoint、训练入口
agent/train/             横向与垂直训练入口
config/                 环境、训练、评估和论文表格参数
env/                    六自由度动力学、引导律、奖励、终止条件、采样和 Gym 环境
eval/                   测试分支：只加载已有模型，不重新训练
experiment/monte_carlo/ Monte Carlo 稳定性与强扰动鲁棒性实验分支
experiment/crosswind/   横风测试实验分支
tools/logging/          轨迹日志读写与 schema
tools/plotting/         单条轨迹与统计结果绘图，3D 单轨迹图不含放大视图
store/best/strategy_a/  随仓库保留的 Strategy A 模型与配置
store/datasets/         stage0 继承初始样本
store/train/            新训练输出，默认不提交到 git
store/eval/             新评估与实验输出，默认不提交到 git
output/                 最终图像输出目录，默认不提交到 git
tests/                  单元测试
```

推荐训练顺序固定为：

```text
stage1 / horizontal -> stage0 / vertical -> overall
```

`overall` 分支负责拼接和评估横向、垂直策略，不再训练第三个独立神经网络。

## 安装

建议使用 Python `>=3.10`，与 `pyproject.toml` 保持一致。

先克隆仓库并进入项目根目录：

```bash
git clone https://github.com/ArthuriesXi/PIHRL_Rocket.git
cd PIHRL_Rocket
```

所有 `python -m ...` 命令都需要在项目根目录运行，也就是包含 `eval/`、`env/`、`store/` 的目录。

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

安装后可以运行快速检查：

```bash
python -m eval.smoke_test
```

## 快速检查

先检查三个环境是否能正常 reset/step：

```bash
python -m eval.smoke_test
```

再跑 1 条 Strategy A 总策略轨迹：

```bash
python -m eval.evaluate_overall_stagewise --episodes 1 --eval-tag smoke_overall
```

结果写入：

```text
store/eval/overall/<eval-tag>/
```

## 训练入口

横向 stage1/horizontal 使用 SAC，并支持姿态阻尼退火：

```bash
python -m agent.train.train_horizontal --mode anneal --target-k 1.0 --timesteps-per-round 100000 --eval-episodes 100
```

垂直 stage0/vertical 使用 PPO，初始条件来自横向成功样本：

```bash
python -m agent.train.train_vertical --round-index 0 --k-damp 1.0 --total-timesteps 100000 --eval-episodes 100
```

训练输出默认写入 `store/train/`。正式训练耗时较长，调试时可以降低 `--timesteps-per-round`、`--total-timesteps` 和 `--eval-episodes`。

## 测试入口

横向策略测试：

```bash
python -m eval.evaluate_horizontal --episodes 100 --eval-tag horizontal_mc100
```

垂直策略测试：

```bash
python -m eval.evaluate_vertical --episodes 100 --eval-tag vertical_mc100
```

总体 Strategy A 测试，推荐入口：

```bash
python -m eval.evaluate_overall_stagewise --episodes 100 --eval-tag overall_strategy_a_mc100
```

`eval.evaluate_overall` 是整体环境兼容入口；论文和复现实验优先使用 `evaluate_overall_stagewise`。

## 单条轨迹评估

横向单条轨迹，输出 3D 轨迹、状态、质量，以及引导律/残差/命令/实际输出动作链路：

```bash
python -m eval.evaluate_single_trajectory --mode horizontal --eval-tag single_horizontal
```

垂直单条轨迹：

```bash
python -m eval.evaluate_single_trajectory --mode vertical --eval-tag single_vertical
```

总体单条轨迹只在初始训练分布下运行一组算例：Strategy A 仍按 `horizontal -> vertical` 拼接执行，pure guidance 对照不做拼接，而是从同一个初始状态直接把引导律目标设为最终着陆目标。图中保留拼接处的原始点和突变，不做有风/无风对比；动作图中两个发动机摆角画在同一个子图中。

```bash
python -m eval.evaluate_single_trajectory --mode overall --eval-tag single_overall
```

输出目录结构示例：

```text
store/eval/overall/single_overall/
  overall_policy_trajectory_with_t0.csv
  overall_pure_guidance_direct_trajectory_with_t0.csv
  figures/overall_compare_state.png
  figures/overall_compare_trajectory_3d.png
  figures/overall_policy_action_chain_real.png
  figures/overall_pure_guidance_direct_action_chain_real.png
```

一次生成横向、垂直、总体三组单条轨迹：

```bash
python -m eval.evaluate_single_trajectory --mode all --eval-tag single_strategy_a
```

## Monte Carlo 与鲁棒性实验

总体 Monte Carlo 稳定性实验：

```bash
python -m experiment.monte_carlo.run_mc_overall --episodes 100 --eval-tag overall_mc100
```

加大扰动后的鲁棒性实验使用 1.5 倍非重叠初始扰动壳：

```bash
python -m experiment.monte_carlo.run_mc_overall_nonoverlap_robustness --episodes 100 --eval-tag overall_robust_1p5x_mc100
```

也可以分别运行横向、垂直阶段的 Monte Carlo：

```bash
python -m experiment.monte_carlo.run_mc_horizontal --episodes 100 --eval-tag horizontal_mc100
python -m experiment.monte_carlo.run_mc_vertical --episodes 100 --eval-tag vertical_mc100
```

## 横风实验

默认风速和方向来自 `config/eval/crosswind.yaml`：

```bash
python -m experiment.crosswind.run_crosswind --episodes-per-case 100 --eval-tag crosswind_mc100
```

快速检查单个风场：

```bash
python -m experiment.crosswind.run_crosswind --episodes-per-case 1 --speeds 0 --directions-deg 0 --eval-tag smoke_crosswind
```

输出包括 `episode_metrics.csv`、`case_metrics.csv`、`success_rate_matrix.csv` 和横风成功率热力图。

## 绘图说明

评估和实验脚本会自动保存轨迹图、状态图、动作链路图和质量变化图。动作链路图会区分：

```text
u_base, u_res, u_cmd, u_actual
```

如果运行时看到 `u_cmd and u_actual differ` 提示，优先检查执行机构限幅、平滑和变化率约束。这不是绘图错误。单条轨迹图都会补上 `t=0` 初始点，动作图采用“推力 + 两个摆角同图”的两行布局，3D 图已按要求移除终端放大视图。

## 测试

```bash
python -m pytest
```

已迁移的 `eval/` 文件均完成可调用性检查；不可用的旧占位入口已删除。

---

## English

## Overview

This repository is a compact PI-HRL six-degree-of-freedom rocket landing project for reproducing and evaluating Strategy A, continuing training, running Monte Carlo stability tests, stronger-perturbation robustness tests, and crosswind experiments.

The core control chain is:

```text
u_base -> u_res -> u_cmd = clip(u_base + u_res, -1, 1) -> u_actual -> 6-DoF dynamics
```

`u_base` is generated by the physics guidance law, `u_res` is the RL residual policy, and the dynamics integrator only uses actuator-constrained `u_actual`. The overall policy is a stagewise stitch of horizontal and vertical policies, not a third standalone neural network.

## Strategy A Assets

Only the minimal Strategy A bundle is kept:

| File | Role |
| --- | --- |
| `store/best/strategy_a/overall_strategy_a.json` | Overall metadata with horizontal/vertical model and config paths. |
| `store/best/strategy_a/horizontal_strategy_a_sac.zip` | stage1/horizontal SAC approach policy. |
| `store/best/strategy_a/vertical_strategy_a_ppo.zip` | stage0/vertical PPO landing policy. |
| `store/best/strategy_a/horizontal_env_config.yaml` | Evaluation config for the horizontal phase. |
| `store/best/strategy_a/vertical_env_config.yaml` | Evaluation config for the vertical phase. |
| `store/best/strategy_a/reference_metrics.json` | Reference metadata for the Strategy A bundle, including the nominal/crosswind single-case seed and stage-wise MC references. |

The small dataset in `store/datasets/stage0_initial_samples/` is included so stage0 can inherit terminal states and executed actions from successful stage1 trajectories.

## Project Layout

```text
agent/                  Training branch: SAC/PPO builders, pipelines, checkpoints, CLIs
agent/train/             Horizontal and vertical training entrypoints
config/                 Environment, training, evaluation, and paper-table configs
env/                    6-DoF dynamics, guidance, rewards, termination, sampling, Gym envs
eval/                   Test branch: load existing models only, no training
experiment/monte_carlo/ Monte Carlo stability and stronger-perturbation robustness branch
experiment/crosswind/   Crosswind experiment branch
tools/logging/          Trajectory logging and schema helpers
tools/plotting/         Single-trajectory and aggregate plotting, no 3D inset zoom
store/best/strategy_a/  Versioned Strategy A models and configs
store/datasets/         stage0 inherited initial samples
store/train/            Generated training outputs, ignored by git
store/eval/             Generated evaluation outputs, ignored by git
output/                 Final figure output, ignored by git
tests/                  Unit tests
```

The required training order is:

```text
stage1 / horizontal -> stage0 / vertical -> overall
```

`overall` stitches and evaluates the two policies; it does not train a separate model.

## Installation

Python `>=3.10` is recommended.

Clone the repository and enter the project root:

```bash
git clone https://github.com/ArthuriesXi/PIHRL_Rocket.git
cd PIHRL_Rocket
```

Run all `python -m ...` commands from the project root, the directory that contains `eval/`, `env/`, and `store/`.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

After installation, run a quick smoke test:

```bash
python -m eval.smoke_test
```

## Quick Check

Check that all three environments can reset and step:

```bash
python -m eval.smoke_test
```

Run one Strategy A overall trajectory:

```bash
python -m eval.evaluate_overall_stagewise --episodes 1 --eval-tag smoke_overall
```

Outputs are written to:

```text
store/eval/overall/<eval-tag>/
```

## Training

Train stage1/horizontal with SAC and damping annealing:

```bash
python -m agent.train.train_horizontal --mode anneal --target-k 1.0 --timesteps-per-round 100000 --eval-episodes 100
```

Train stage0/vertical with PPO using inherited stage1 successful samples:

```bash
python -m agent.train.train_vertical --round-index 0 --k-damp 1.0 --total-timesteps 100000 --eval-episodes 100
```

Training outputs are written to `store/train/`. For debugging, reduce `--timesteps-per-round`, `--total-timesteps`, and `--eval-episodes`.

## Evaluation

Horizontal policy:

```bash
python -m eval.evaluate_horizontal --episodes 100 --eval-tag horizontal_mc100
```

Vertical policy:

```bash
python -m eval.evaluate_vertical --episodes 100 --eval-tag vertical_mc100
```

Recommended overall Strategy A evaluation:

```bash
python -m eval.evaluate_overall_stagewise --episodes 100 --eval-tag overall_strategy_a_mc100
```

`eval.evaluate_overall` is kept as a runnable whole-env compatibility entrypoint. Use `evaluate_overall_stagewise` for stagewise Strategy A reproduction.

## Single-Trajectory Evaluation

Horizontal single trajectory with 3D, state, mass, and guidance/residual/command/actual action-chain plots:

```bash
python -m eval.evaluate_single_trajectory --mode horizontal --eval-tag single_horizontal
```

Vertical single trajectory:

```bash
python -m eval.evaluate_single_trajectory --mode vertical --eval-tag single_vertical
```

Overall single trajectory runs one case from the initial training distribution. Strategy A is still evaluated as the `horizontal -> vertical` stitched policy, while the pure-guidance baseline is not stitched: it starts from the same initial state and directly targets the final landing point. Plots keep the original handoff point and transition jump, do not compare wind/no-wind cases, and action figures use a two-row layout with thrust on top and both engine gimbal angles in one lower subplot.

```bash
python -m eval.evaluate_single_trajectory --mode overall --eval-tag single_overall
```

Example output layout:

```text
store/eval/overall/single_overall/
  overall_policy_trajectory_with_t0.csv
  overall_pure_guidance_direct_trajectory_with_t0.csv
  figures/overall_compare_state.png
  figures/overall_compare_trajectory_3d.png
  figures/overall_policy_action_chain_real.png
  figures/overall_pure_guidance_direct_action_chain_real.png
```

Generate horizontal, vertical, and overall single trajectories in one command:

```bash
python -m eval.evaluate_single_trajectory --mode all --eval-tag single_strategy_a
```

## Monte Carlo And Robustness

Overall Monte Carlo stability:

```bash
python -m experiment.monte_carlo.run_mc_overall --episodes 100 --eval-tag overall_mc100
```

This initial-distribution experiment writes the full-circle redistributed aggregate trajectory figure and landing-point figure:

```text
store/eval/overall/overall_mc100/figures/mc100_all_trajectories_3d.png
store/eval/overall/overall_mc100/figures/mc100_landing_points_adaptive.png
```

Stronger-perturbation robustness with a 1.5x non-overlap initial shell:

```bash
python -m experiment.monte_carlo.run_mc_overall_nonoverlap_robustness --episodes 100 --eval-tag overall_robust_1p5x_mc100
```

This command first evaluates the stronger-perturbation shell, then automatically re-runs the plotting trajectories so the same output folder contains:

```text
store/eval/overall/overall_robust_1p5x_mc100/figures/mc100_all_trajectories_3d.png
store/eval/overall/overall_robust_1p5x_mc100/figures/mc100_landing_points_adaptive.png
store/eval/overall/overall_robust_1p5x_mc100/figures/mc100_landing_points_adaptive_inset.png
```

The robustness landing figure keeps all landing points in the main panel and uses a fixed `[-0.5, 0.5] m` inset for the central successful cluster.

Stage-wise Monte Carlo:

```bash
python -m experiment.monte_carlo.run_mc_horizontal --episodes 100 --eval-tag horizontal_mc100
python -m experiment.monte_carlo.run_mc_vertical --episodes 100 --eval-tag vertical_mc100
```

## Crosswind

Default wind speeds and directions are loaded from `config/eval/crosswind.yaml`:

```bash
python -m experiment.crosswind.run_crosswind --episodes-per-case 100 --eval-tag crosswind_mc100
```

Smoke test with one wind case:

```bash
python -m experiment.crosswind.run_crosswind --episodes-per-case 1 --speeds 0 --directions-deg 0 --eval-tag smoke_crosswind
```

Outputs include `episode_metrics.csv`, `case_metrics.csv`, `success_rate_matrix.csv`, and a crosswind success-rate heatmap.

## Plotting Notes

Evaluation and experiment scripts save trajectory, state, action-chain, and mass plots automatically. The action-chain plot separates:

```text
u_base, u_res, u_cmd, u_actual
```

If you see a `u_cmd and u_actual differ` notice, check actuator limits, smoothing, and rate constraints first. This is not a plotting error. Single-trajectory plots include the `t=0` initial point, action figures use the thrust-plus-combined-gimbal layout, and the 3D plot has no terminal inset zoom.

## Tests

```bash
python -m pytest
```

All migrated `eval/` files were checked for callable entrypoints; unusable old placeholders were removed.
