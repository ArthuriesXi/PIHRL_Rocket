# 本文件用于执行 overall 拼接策略评估，并导出成功算例图。

"""Overall stitched-policy evaluation entrypoint."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC

from env.core.constants import PROJECT_ROOT
from env.gym_envs.overall_env import OverallRocketEnv
from eval.metrics import (
    collect_metrics,
    compute_success_rate,
    fuel_consumption,
    terminal_angular_rate,
    terminal_attitude_error,
    terminal_position_error,
    terminal_velocity_error,
)
from eval.report import save_report
from tools.logging.writer import write_trajectory_csv
from tools.plotting.plot_action_chain import plot_action_chain
from tools.plotting.plot_mass import plot_mass
from tools.plotting.plot_state import plot_state
from tools.plotting.plot_trajectory_3d import plot_trajectory_3d


def _terminal_state_and_euler(info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    state_vec = np.asarray(info.get("state_vector", np.zeros(14, dtype=np.float64)), dtype=np.float64)
    euler_deg = np.asarray(info.get("euler_deg", [0.0, -90.0, 0.0]), dtype=np.float64)
    return state_vec, euler_deg


def _single_rollout(
    env: OverallRocketEnv,
    horizontal_model: SAC,
    vertical_model: PPO,
    *,
    seed: int,
    vertical_action_scale: np.ndarray,
) -> dict[str, Any]:
    obs, reset_info = env.reset(seed=int(seed))
    done = False
    step_count = 0
    episode_reward = 0.0
    info: dict[str, Any] = {}
    stage_counter: Counter[str] = Counter()

    while not done:
        stage = str(reset_info.get("stage") if step_count == 0 else info.get("stage", "horizontal"))
        stage_counter[stage] += 1
        if stage == "horizontal":
            action, _ = horizontal_model.predict(obs, deterministic=True)
        else:
            action, _ = vertical_model.predict(obs, deterministic=True)
            action = np.clip(np.asarray(action, dtype=np.float32) * vertical_action_scale, -1.0, 1.0)

        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += float(reward)
        done = bool(terminated or truncated)
        step_count += 1

        # Safety guard: env itself has max_time timeout, this is only to avoid accidental infinite loops.
        if step_count > 5000:
            info = dict(info)
            info["success"] = False
            info["failure_reason"] = "step_guard_exceeded"
            break

    initial_state = reset_info.get("initial_state_vector")
    if initial_state is None:
        initial_state = env.initial_state_vector.copy()

    return {
        "initial_state_vector": np.asarray(initial_state, dtype=np.float64),
        "episode_reward": float(episode_reward),
        "info": info,
        "stage_counter": dict(stage_counter),
        "trajectory_rows": env.get_trajectory(),
    }


def evaluate_overall_stitched(
    *,
    horizontal_model_path: Path,
    vertical_model_path: Path,
    overall_env_config_path: Path,
    eval_tag: str,
    episodes: int,
    seed: int,
    vertical_action_scale: tuple[float, float, float],
) -> dict[str, Any]:
    os.environ["PIHRL_OVERALL_ENV_CONFIG"] = str(overall_env_config_path)
    eval_dir = PROJECT_ROOT / "store/eval/overall" / eval_tag
    fig_dir = eval_dir / "figures"
    eval_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    env = OverallRocketEnv()
    horizontal_model = SAC.load(str(horizontal_model_path))
    vertical_model = PPO.load(str(vertical_model_path))
    vertical_scale_np = np.asarray(vertical_action_scale, dtype=np.float32).reshape(3)

    target_pos = env.vertical_task.target_position
    target_vel = env.vertical_task.target_velocity
    target_state = np.concatenate([target_pos, np.zeros(11, dtype=np.float64)])

    rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    failure_counter: Counter[str] = Counter()
    stage_steps_total: Counter[str] = Counter()
    first_success_traj: list[dict[str, Any]] | None = None

    for ep in range(int(episodes)):
        rollout = _single_rollout(
            env,
            horizontal_model,
            vertical_model,
            seed=int(seed + ep),
            vertical_action_scale=vertical_scale_np,
        )
        info = rollout["info"]
        terminal_state, terminal_euler = _terminal_state_and_euler(info)
        initial_state = np.asarray(rollout["initial_state_vector"], dtype=np.float64)
        success = bool(info.get("success", False))
        reason = "success" if success else str(info.get("failure_reason") or info.get("raw_failure_reason") or "unknown")
        if success and first_success_traj is None:
            first_success_traj = list(rollout["trajectory_rows"])
        if not success:
            failure_counter[reason] += 1
        stage_counter = {str(k): int(v) for k, v in rollout["stage_counter"].items()}
        stage_steps_total.update(stage_counter)

        rows.append(
            {
                "episode": int(ep + 1),
                "reward": float(rollout["episode_reward"]),
                "success": bool(success),
                "failure_reason": reason,
                "terminal_position_error": terminal_position_error(terminal_state, target_state),
                "terminal_velocity_error": terminal_velocity_error(terminal_state, target_vel),
                "terminal_attitude_error": terminal_attitude_error(terminal_euler, target_theta_deg=-90.0),
                "terminal_angular_rate": terminal_angular_rate(terminal_state),
                "fuel_consumption": fuel_consumption(float(initial_state[13]), float(terminal_state[13])),
                "terminal_x": float(terminal_state[0]),
                "terminal_y": float(terminal_state[1]),
                "terminal_z": float(terminal_state[2]),
                "terminal_vx": float(terminal_state[3]),
                "terminal_vy": float(terminal_state[4]),
                "terminal_vz": float(terminal_state[5]),
                "terminal_psi": float(terminal_euler[0]),
                "terminal_theta": float(terminal_euler[1]),
                "terminal_gamma": float(terminal_euler[2]),
                "horizontal_steps": int(stage_counter.get("horizontal", 0)),
                "vertical_steps": int(stage_counter.get("vertical", 0)),
                "k_damp": float(env.env_cfg.k_damp),
            }
        )
        results.append({"success": bool(success)})

    episodes_df = pd.DataFrame(rows)
    episodes_df.to_csv(eval_dir / "episode_metrics.csv", index=False)

    success_rate = compute_success_rate(results)
    summary = collect_metrics(
        success_rate=float(success_rate),
        pos_err=float(episodes_df["terminal_position_error"].mean()),
        vel_err=float(episodes_df["terminal_velocity_error"].mean()),
        att_err=float(episodes_df["terminal_attitude_error"].mean()),
        omega_norm=float(episodes_df["terminal_angular_rate"].mean()),
        fuel_used=float(episodes_df["fuel_consumption"].mean()),
        k_damp=float(env.env_cfg.k_damp),
    )
    summary.update(
        {
            "episodes": int(episodes),
            "seed": int(seed),
            "horizontal_model_path": str(horizontal_model_path),
            "vertical_model_path": str(vertical_model_path),
            "overall_env_config_path": str(overall_env_config_path),
            "vertical_action_scale": [float(v) for v in vertical_action_scale],
            "failure_counts": {str(k): int(v) for k, v in failure_counter.items()},
            "stage_steps_total": {str(k): int(v) for k, v in stage_steps_total.items()},
        }
    )
    save_report(summary, eval_dir, title="Overall Stitched Evaluation")
    pd.DataFrame([summary]).to_csv(eval_dir / "metrics.csv", index=False)

    (eval_dir / "config.json").write_text(
        json.dumps(
            {
                "episodes": int(episodes),
                "seed": int(seed),
                "horizontal_model_path": str(horizontal_model_path),
                "vertical_model_path": str(vertical_model_path),
                "overall_env_config_path": str(overall_env_config_path),
                "vertical_action_scale": [float(v) for v in vertical_action_scale],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if first_success_traj is not None:
        success_csv = write_trajectory_csv(first_success_traj, eval_dir / "success_case_trajectory.csv")
        plot_trajectory_3d(success_csv, fig_dir / "success_case_trajectory_3d.png")
        plot_state(success_csv, fig_dir / "success_case_state.png")
        plot_action_chain(success_csv, fig_dir / "success_case_action_chain.png", combine_gimbal=True, real_scale=True)
        plot_mass(success_csv, fig_dir / "success_case_mass.png")

    env.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--horizontal-model-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/horizontal_strategy_a_sac.zip",
    )
    parser.add_argument(
        "--vertical-model-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/vertical_strategy_a_ppo.zip",
    )
    parser.add_argument(
        "--overall-env-config-path",
        type=Path,
        default=PROJECT_ROOT / "config/env/overall.yaml",
    )
    parser.add_argument("--eval-tag", type=str, default="strategy_a_overall_env_eval")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=910000)
    parser.add_argument("--vertical-action-scale", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    args = parser.parse_args()

    summary = evaluate_overall_stitched(
        horizontal_model_path=args.horizontal_model_path,
        vertical_model_path=args.vertical_model_path,
        overall_env_config_path=args.overall_env_config_path,
        eval_tag=args.eval_tag,
        episodes=args.episodes,
        seed=args.seed,
        vertical_action_scale=tuple(args.vertical_action_scale),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
