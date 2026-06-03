# Re-run stronger-perturbation overall episodes and extend selected failures for aggregate plotting.

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC

import env.gym_envs as gym_envs_module
from env.core.action import ActuatorState
from env.core.constants import PROJECT_ROOT
from env.gym_envs.horizontal_env import HorizontalRocketEnv
from env.gym_envs.vertical_env import VerticalRocketEnv
from eval.evaluate_overall_stagewise import (
    _row_to_vertical_sample,
    _set_env_k_damp,
    _single_rollout_horizontal,
)
from experiment.monte_carlo.run_mc_overall import _combine_stagewise_rows, _render_figures
from experiment.monte_carlo.run_mc_overall_nonoverlap_robustness import _build_nonoverlap_sampler
from tools.logging.writer import write_trajectory_csv


def _resolve_project_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _is_attitude_failure_reason(reason: str) -> bool:
    normalized = str(reason).strip().lower()
    return ("roll_angle_limit" in normalized) or ("vertical_theta_window_violation" in normalized)


def _single_rollout_vertical_with_touchdown_extension(
    env: VerticalRocketEnv,
    model: PPO,
    *,
    sample,
    seed: int,
    touchdown_y: float,
    extend_failed_to_touchdown: bool = True,
) -> dict[str, Any]:
    env.reset(seed=int(seed))
    env.state = sample.state.copy()
    env.initial_state_vector = sample.state.to_vector().copy()
    env.initial_vertical_sample = sample
    env.time = 0.0
    env.prev_phi = 0.0
    env.trajectory = []
    env.actuator_state = ActuatorState()
    env.prev_u_actual_for_jerk = np.zeros(3, dtype=np.float64)
    env.active_stage = "vertical"
    env._apply_vertical_initial_action()

    obs = env._normalize_obs(env.state)
    max_steps = int(np.ceil(env.env_cfg.max_time / (env.env_cfg.dt * env.env_cfg.frame_skip))) + 5
    info: dict[str, Any] = {"stage": "vertical"}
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

    original_success = bool(info.get("success", False))
    original_failure_reason = str(info.get("failure_reason") or info.get("raw_failure_reason") or "")
    extension_steps = 0
    stop_reason_plot = "env_done"

    if extend_failed_to_touchdown and (not original_success):
        state_vec = np.asarray(info.get("state_vector", env.state.to_vector()), dtype=np.float64)
        y = float(state_vec[1])
        vy = float(state_vec[4])
        if y <= float(touchdown_y):
            stop_reason_plot = "touchdown_at_fail_step"
        elif vy > 0.0:
            stop_reason_plot = "vy_positive_at_fail_step"
        else:
            max_extra = max_steps * 10
            for _ in range(max_extra):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                _ = terminated
                _ = truncated
                reward_sum += float(reward)
                extension_steps += 1
                state_vec = np.asarray(info.get("state_vector", env.state.to_vector()), dtype=np.float64)
                y = float(state_vec[1])
                vy = float(state_vec[4])
                if y <= float(touchdown_y):
                    stop_reason_plot = "touchdown_after_extension"
                    break
                if vy > 0.0:
                    stop_reason_plot = "vy_positive_after_extension"
                    break
            else:
                stop_reason_plot = "extension_step_guard"
    elif original_success:
        stop_reason_plot = "success_window_hit"
    else:
        stop_reason_plot = "non_attitude_failure_no_extension"

    return {
        "episode_reward": float(reward_sum),
        "info": info,
        "trajectory_rows": env.get_trajectory(),
        "original_success": bool(original_success),
        "original_failure_reason": original_failure_reason,
        "extension_steps": int(extension_steps),
        "stop_reason_plot": str(stop_reason_plot),
    }


def _read_source_success_labels(source_dir: Path) -> tuple[dict[int, bool], dict[int, str]]:
    source_episode_csv = source_dir / "episode_metrics.csv"
    if not source_episode_csv.exists():
        raise FileNotFoundError(f"Missing source episode metrics: {source_episode_csv}")
    source_ep_df = pd.read_csv(source_episode_csv)
    required = {"episode", "success", "failure_reason"}
    missing = required.difference(source_ep_df.columns)
    if missing:
        raise KeyError(f"Source episode_metrics.csv missing columns: {sorted(missing)}")
    source_success = {
        int(r["episode"]): str(r["success"]).strip().lower() in {"1", "true", "yes", "y", "t"}
        for _, r in source_ep_df[["episode", "success"]].iterrows()
    }
    source_failure_reason = {
        int(r["episode"]): str(r["failure_reason"])
        for _, r in source_ep_df[["episode", "failure_reason"]].iterrows()
    }
    return source_success, source_failure_reason


def run_rerun_plot_touchdown(
    *,
    source_eval_tag: str,
    plot_eval_tag: str,
    reuse_existing: bool = True,
    force_rerun_episodes: set[int] | None = None,
) -> dict[str, Any]:
    if force_rerun_episodes is None:
        force_rerun_episodes = set()

    source_dir = PROJECT_ROOT / "store/eval/overall" / str(source_eval_tag)
    setup_path = source_dir / "nonoverlap_perturbation_setup.json"
    if not setup_path.exists():
        raise FileNotFoundError(f"Missing setup file: {setup_path}")
    setup = json.loads(setup_path.read_text(encoding="utf-8"))

    strategy_json_path = _resolve_project_path(setup["strategy_json_path"])
    strategy = json.loads(strategy_json_path.read_text(encoding="utf-8"))
    horizontal_env_config_path = _resolve_project_path(strategy["horizontal_env_config_path"])
    vertical_env_config_path = _resolve_project_path(strategy["vertical_env_config_path"])
    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(horizontal_env_config_path)
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(vertical_env_config_path)
    episodes = int(setup["episodes"])
    seed = int(setup["seed"])
    k_damp = float(setup["k_damp"])
    source_success, source_failure_reason = _read_source_success_labels(source_dir)

    out_dir = PROJECT_ROOT / "store/eval/overall" / str(plot_eval_tag)
    fig_dir = out_dir / "figures"
    traj_dir = out_dir / "trajectories"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    same_output_dir = source_dir.resolve() == out_dir.resolve()
    plot_episode_csv = out_dir / ("plot_episode_metrics.csv" if same_output_dir else "episode_metrics.csv")

    sampler, sampler_meta = _build_nonoverlap_sampler()
    original_sampler = gym_envs_module.sample_horizontal_initial_state
    gym_envs_module.sample_horizontal_initial_state = sampler

    h_env = HorizontalRocketEnv()
    v_env = VerticalRocketEnv(require_dataset=False)
    _set_env_k_damp(h_env, k_damp)
    _set_env_k_damp(v_env, k_damp)
    h_step_dt = float(h_env.env_cfg.dt * h_env.env_cfg.frame_skip)
    touchdown_y = float(v_env.vertical_task.success_window["y"][0])

    h_model = SAC.load(str(_resolve_project_path(strategy["horizontal_model_path"])))
    v_model = PPO.load(str(_resolve_project_path(strategy["vertical_model_path"])))

    trajectory_dfs: list[pd.DataFrame] = []
    success_flags: list[bool] = []
    rows: list[dict[str, Any]] = []
    failure_counter: Counter[str] = Counter()
    stop_counter: Counter[str] = Counter()

    try:
        for ep in range(episodes):
            ep_idx = int(ep + 1)
            ep_seed = int(seed + ep)
            ep_traj_path = traj_dir / f"episode_{ep_idx:03d}_trajectory.csv"

            if reuse_existing and ep_traj_path.exists() and (ep_idx not in force_rerun_episodes):
                cdf = pd.read_csv(ep_traj_path)
                original_success = bool(source_success.get(ep_idx, False))
                reason = "success" if original_success else source_failure_reason.get(ep_idx, "unknown")
                if not original_success:
                    failure_counter[str(reason)] += 1
                stop_counter["existing_reused"] += 1
                trajectory_dfs.append(cdf)
                success_flags.append(original_success)
                rows.append(
                    {
                        "episode": ep_idx,
                        "seed": ep_seed,
                        "success": bool(original_success),
                        "original_success": bool(original_success),
                        "failure_reason_original": reason if not original_success else "success",
                        "horizontal_success": np.nan,
                        "vertical_success_original": np.nan,
                        "stop_reason_plot": "existing_reused",
                        "extension_steps": np.nan,
                        "landing_x": float(cdf["x"].iloc[-1]) if not cdf.empty else np.nan,
                        "landing_y": float(cdf["y"].iloc[-1]) if not cdf.empty else np.nan,
                        "landing_z": float(cdf["z"].iloc[-1]) if not cdf.empty else np.nan,
                        "landing_vy": float(cdf["vy"].iloc[-1]) if not cdf.empty else np.nan,
                    }
                )
                continue

            h_roll = _single_rollout_horizontal(h_env, h_model, ep_seed)
            h_ok = bool(h_roll["info"].get("success", False))
            h_rows = list(h_roll["trajectory_rows"])
            h_reason = str(h_roll["info"].get("failure_reason") or h_roll["info"].get("raw_failure_reason") or "")

            if not h_rows:
                combined_rows: list[dict[str, Any]] = []
                v_roll = {
                    "original_success": False,
                    "original_failure_reason": "horizontal_empty_trajectory",
                    "extension_steps": 0,
                    "stop_reason_plot": "no_trajectory",
                    "trajectory_rows": [],
                }
                v_ok = False
                reason = "horizontal:empty_trajectory"
            else:
                sample = _row_to_vertical_sample(h_rows[-1])
                source_is_success = bool(source_success.get(ep_idx, False))
                source_reason = str(source_failure_reason.get(ep_idx, ""))
                source_is_attitude_fail = (not source_is_success) and _is_attitude_failure_reason(source_reason)
                v_roll = _single_rollout_vertical_with_touchdown_extension(
                    v_env,
                    v_model,
                    sample=sample,
                    seed=ep_seed + 100000,
                    touchdown_y=touchdown_y,
                    extend_failed_to_touchdown=bool(source_is_attitude_fail),
                )
                if source_is_success:
                    v_roll["stop_reason_plot"] = "source_success_no_extension"
                v_ok = bool(v_roll["original_success"])
                combined_rows = _combine_stagewise_rows(h_rows, list(v_roll["trajectory_rows"]), horizontal_step_dt=h_step_dt)
                if h_ok and v_ok:
                    reason = "success"
                elif not h_ok:
                    reason = "horizontal:" + h_reason
                else:
                    reason = "vertical:" + str(v_roll["original_failure_reason"])

            original_success = bool(source_success.get(ep_idx, bool(h_ok and v_ok)))
            if original_success:
                reason = "success"
            else:
                reason = source_failure_reason.get(ep_idx, reason)
                failure_counter[str(reason)] += 1
            stop_counter[str(v_roll["stop_reason_plot"])] += 1

            if combined_rows:
                write_trajectory_csv(combined_rows, ep_traj_path)
                cdf = pd.DataFrame(combined_rows)
                trajectory_dfs.append(cdf)
            else:
                cdf = pd.DataFrame()
                trajectory_dfs.append(cdf)

            success_flags.append(original_success)
            rows.append(
                {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "success": bool(original_success),
                    "original_success": bool(original_success),
                    "failure_reason_original": reason if not original_success else "success",
                    "horizontal_success": bool(h_ok),
                    "vertical_success_original": bool(v_ok),
                    "stop_reason_plot": str(v_roll["stop_reason_plot"]),
                    "extension_steps": int(v_roll["extension_steps"]),
                    "landing_x": float(cdf["x"].iloc[-1]) if not cdf.empty else np.nan,
                    "landing_y": float(cdf["y"].iloc[-1]) if not cdf.empty else np.nan,
                    "landing_z": float(cdf["z"].iloc[-1]) if not cdf.empty else np.nan,
                    "landing_vy": float(cdf["vy"].iloc[-1]) if not cdf.empty else np.nan,
                }
            )
    finally:
        h_env.close()
        v_env.close()
        gym_envs_module.sample_horizontal_initial_state = original_sampler

    ep_df = pd.DataFrame(rows)
    ep_df.to_csv(plot_episode_csv, index=False)
    fig_info = _render_figures(trajectory_dfs, success_flags, fig_dir=fig_dir, landing_inset=True)
    landing_df = fig_info["landing_df"]
    landing_csv = Path(fig_info["landing_plot_csv"])
    landing_df.to_csv(landing_csv, index=False)

    summary = {
        "source_eval_tag": str(source_eval_tag),
        "plot_eval_tag": str(plot_eval_tag),
        "episodes": int(episodes),
        "seed": int(seed),
        "k_damp": float(k_damp),
        "touchdown_y": float(touchdown_y),
        "success_rate_original_criteria": float(ep_df["original_success"].mean()) if not ep_df.empty else 0.0,
        "failure_counts_original_criteria": {str(k): int(v) for k, v in failure_counter.items()},
        "stop_reason_counts_plot_rollout": {str(k): int(v) for k, v in stop_counter.items()},
        "trajectory_3d_path": str(fig_info["trajectory_3d_path"]),
        "landing_plot_path": str(fig_info["landing_plot_path"]),
        "landing_inset_plot_path": str(fig_info.get("landing_inset_plot_path", "")),
        "landing_plot_csv": str(landing_csv),
        "landing_inset_csv": str(fig_info.get("landing_inset_csv", "")),
        "plot_episode_metrics_csv": str(plot_episode_csv),
        "output_dir": str(out_dir),
        "nonoverlap_setup": sampler_meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _parse_episode_set(raw: str) -> set[int]:
    result: set[int] = set()
    for token in str(raw).split(","):
        token = token.strip()
        if token:
            result.add(int(token))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-eval-tag",
        type=str,
        default="overall_strategyA_nonoverlap_perturb1p5x_mc100_20260524_run1",
    )
    parser.add_argument(
        "--plot-eval-tag",
        type=str,
        default=f"overall_strategyA_nonoverlap_touchdownplot_mc100_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    parser.add_argument("--no-reuse-existing", action="store_true")
    parser.add_argument(
        "--force-rerun-episodes",
        type=str,
        default="",
        help="Comma-separated 1-based episode indices to rerun even if trajectory csv already exists.",
    )
    args = parser.parse_args()

    summary = run_rerun_plot_touchdown(
        source_eval_tag=str(args.source_eval_tag),
        plot_eval_tag=str(args.plot_eval_tag),
        reuse_existing=not bool(args.no_reuse_existing),
        force_rerun_episodes=_parse_episode_set(args.force_rerun_episodes),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
