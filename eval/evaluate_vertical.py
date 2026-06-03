"""Evaluate the stage0/vertical PPO policy."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from env.core.constants import PROJECT_ROOT
from env.gym_envs.vertical_env import VerticalRocketEnv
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


DEFAULT_STAGE0_SAMPLES = PROJECT_ROOT / "store/datasets/stage0_initial_samples/samples_20260522_123816.csv"


def _ensure_default_stage0_dataset() -> str | None:
    if os.environ.get("PIHRL_STAGE0_INITIAL_SAMPLES_PATH", "").strip():
        return None
    if DEFAULT_STAGE0_SAMPLES.exists():
        os.environ["PIHRL_STAGE0_INITIAL_SAMPLES_PATH"] = str(DEFAULT_STAGE0_SAMPLES)
        return str(DEFAULT_STAGE0_SAMPLES)
    return None


def _set_env_k_damp(env: VerticalRocketEnv, k_damp: float) -> None:
    env.env_cfg.k_damp = float(k_damp)
    env.env_raw_cfg.setdefault("control", {})
    env.env_raw_cfg["control"]["k_damp"] = float(k_damp)


def _terminal_state_and_euler(info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    state_vec = np.asarray(info.get("state_vector", np.zeros(14, dtype=np.float64)), dtype=np.float64)
    euler_deg = np.asarray(info.get("euler_deg", [0.0, -90.0, 0.0]), dtype=np.float64)
    return state_vec, euler_deg


def _single_rollout(env: VerticalRocketEnv, model: PPO, seed: int) -> dict[str, Any]:
    obs, reset_info = env.reset(seed=int(seed))
    max_steps = int(np.ceil(env.env_cfg.max_time / (env.env_cfg.dt * env.env_cfg.frame_skip))) + 5
    info: dict[str, Any] = {}
    reward_sum = 0.0
    done = False
    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum += float(reward)
        done = bool(terminated or truncated)
        if done:
            break
    if not done:
        info = dict(info)
        info["success"] = False
        info["failure_reason"] = "max_steps_exceeded"
    init_state = reset_info.get("initial_state_vector")
    if init_state is None:
        init_state = env.initial_state_vector.copy()
    return {
        "episode_reward": float(reward_sum),
        "initial_state_vector": np.asarray(init_state, dtype=np.float64),
        "info": info,
        "trajectory_rows": env.get_trajectory(),
    }


def evaluate_vertical(
    *,
    model_path: Path,
    env_config_path: Path,
    eval_tag: str,
    episodes: int,
    seed: int,
    k_damp: float | None,
    require_dataset: bool,
) -> dict[str, Any]:
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(env_config_path)
    dataset_override = _ensure_default_stage0_dataset()
    out_dir = PROJECT_ROOT / "store/eval/vertical" / eval_tag
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    env = VerticalRocketEnv(require_dataset=bool(require_dataset))
    if k_damp is not None:
        _set_env_k_damp(env, float(k_damp))
    model = PPO.load(str(model_path))

    target_pos = env.vertical_task.target_position
    target_vel = env.vertical_task.target_velocity
    target_state = np.concatenate([target_pos, np.zeros(11, dtype=np.float64)])

    rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    failure_counter: Counter[str] = Counter()
    first_success_rows: list[dict[str, Any]] | None = None

    for ep in range(int(episodes)):
        rollout = _single_rollout(env, model, seed=int(seed + ep))
        info = rollout["info"]
        terminal_state, terminal_euler = _terminal_state_and_euler(info)
        initial_state = np.asarray(rollout["initial_state_vector"], dtype=np.float64)
        success = bool(info.get("success", False))
        reason = "success" if success else str(info.get("failure_reason") or info.get("raw_failure_reason") or "unknown")
        if not success:
            failure_counter[reason] += 1
        elif first_success_rows is None:
            first_success_rows = list(rollout["trajectory_rows"])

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
                "steps": int(len(rollout["trajectory_rows"])),
                "k_damp": float(env.env_cfg.k_damp),
            }
        )
        results.append({"success": bool(success)})

    ep_df = pd.DataFrame(rows)
    ep_df.to_csv(out_dir / "episode_metrics.csv", index=False)
    summary = collect_metrics(
        success_rate=compute_success_rate(results),
        pos_err=float(ep_df["terminal_position_error"].mean()),
        vel_err=float(ep_df["terminal_velocity_error"].mean()),
        att_err=float(ep_df["terminal_attitude_error"].mean()),
        omega_norm=float(ep_df["terminal_angular_rate"].mean()),
        fuel_used=float(ep_df["fuel_consumption"].mean()),
        k_damp=float(env.env_cfg.k_damp),
    )
    summary.update(
        {
            "episodes": int(episodes),
            "seed": int(seed),
            "model_path": str(model_path),
            "env_config_path": str(env_config_path),
            "require_dataset": bool(require_dataset),
            "stage0_samples_path": os.environ.get("PIHRL_STAGE0_INITIAL_SAMPLES_PATH", ""),
            "default_dataset_override_applied": dataset_override,
            "failure_counts": {str(k): int(v) for k, v in failure_counter.items()},
        }
    )
    pd.DataFrame([summary]).to_csv(out_dir / "metrics.csv", index=False)
    save_report(summary, out_dir, title="Vertical Policy Evaluation")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "episodes": int(episodes),
                "seed": int(seed),
                "k_damp": float(env.env_cfg.k_damp),
                "model_path": str(model_path),
                "env_config_path": str(env_config_path),
                "require_dataset": bool(require_dataset),
                "stage0_samples_path": os.environ.get("PIHRL_STAGE0_INITIAL_SAMPLES_PATH", ""),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if first_success_rows is not None:
        success_csv = write_trajectory_csv(first_success_rows, out_dir / "success_case_trajectory.csv")
        plot_trajectory_3d(success_csv, fig_dir / "success_case_3d.png")
        plot_state(success_csv, fig_dir / "success_case_state.png")
        plot_action_chain(success_csv, fig_dir / "success_case_action_chain.png", combine_gimbal=True, real_scale=True)
        plot_mass(success_csv, fig_dir / "success_case_mass.png")

    env.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/vertical_strategy_a_ppo.zip",
    )
    parser.add_argument(
        "--env-config-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/vertical_env_config.yaml",
    )
    parser.add_argument("--eval-tag", type=str, default="vertical_strategy_a_eval")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1040000)
    parser.add_argument("--k-damp", type=float, default=None)
    parser.add_argument("--no-require-dataset", action="store_true")
    args = parser.parse_args()

    summary = evaluate_vertical(
        model_path=args.model_path,
        env_config_path=args.env_config_path,
        eval_tag=str(args.eval_tag),
        episodes=int(args.episodes),
        seed=int(args.seed),
        k_damp=args.k_damp,
        require_dataset=(not bool(args.no_require_dataset)),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
