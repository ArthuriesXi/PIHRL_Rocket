# 本文件用于按训练时分阶段方式拼接 horizontal+vertical，并评估整体成功率与摆角指标。

"""Stagewise overall evaluation: horizontal rollout -> vertical rollout."""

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

from env.core.action import ActuatorState
from env.core.constants import PROJECT_ROOT
from env.core.state import RocketState
from env.gym_envs.horizontal_env import HorizontalRocketEnv
from env.gym_envs.vertical_env import VerticalRocketEnv
from env.sampling.initial_vertical import VerticalInitialSample, _sanitize_inherited_quaternion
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


def _set_env_k_damp(env: HorizontalRocketEnv | VerticalRocketEnv, k_damp: float) -> None:
    env.env_cfg.k_damp = float(k_damp)
    env.env_raw_cfg.setdefault("control", {})
    env.env_raw_cfg["control"]["k_damp"] = float(k_damp)


def _single_rollout_horizontal(env: HorizontalRocketEnv, model: SAC, seed: int) -> dict[str, Any]:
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


def _row_to_vertical_sample(row: dict[str, Any]) -> VerticalInitialSample:
    q = _sanitize_inherited_quaternion(np.array([row["q0"], row["q1"], row["q2"], row["q3"]], dtype=np.float64))
    state = RocketState(
        position=np.array([row["x"], row["y"], row["z"]], dtype=np.float64),
        velocity=np.array([row["vx"], row["vy"], row["vz"]], dtype=np.float64),
        quaternion=q,
        omega=np.array([row["wx"], row["wy"], row["wz"]], dtype=np.float64),
        mass=float(row["mass"]),
    )
    actions = {
        "u_base": np.array([row["u_base_T"], row["u_base_yaw"], row["u_base_pitch"]], dtype=np.float64),
        "u_res": np.array([row["u_res_T"], row["u_res_yaw"], row["u_res_pitch"]], dtype=np.float64),
        "u_cmd": np.array([row["u_cmd_T"], row["u_cmd_yaw"], row["u_cmd_pitch"]], dtype=np.float64),
        "u_actual": np.array([row["u_actual_T"], row["u_actual_yaw"], row["u_actual_pitch"]], dtype=np.float64),
        "T_actual": float(row["T_actual"]),
        "delta_yaw_actual": float(row["delta_yaw_actual"]),
        "delta_pitch_actual": float(row["delta_pitch_actual"]),
    }
    return VerticalInitialSample(
        state=state,
        actions=actions,
        source_path="stagewise_from_horizontal_terminal",
        source_index=0,
    )


def _single_rollout_vertical_from_sample(
    env: VerticalRocketEnv,
    model: PPO,
    *,
    sample: VerticalInitialSample,
    seed: int,
) -> dict[str, Any]:
    # Reset first to clear episode internals.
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
    return {
        "episode_reward": float(reward_sum),
        "info": info,
        "trajectory_rows": env.get_trajectory(),
    }


def _vertical_tvc_stats_deg(trajectory_rows: list[dict[str, Any]]) -> tuple[float, float, float]:
    if not trajectory_rows:
        return 0.0, 0.0, 0.0
    yaw = np.rad2deg(np.abs(np.asarray([float(r.get("delta_yaw_actual", 0.0)) for r in trajectory_rows], dtype=np.float64)))
    pitch = np.rad2deg(
        np.abs(np.asarray([float(r.get("delta_pitch_actual", 0.0)) for r in trajectory_rows], dtype=np.float64))
    )
    max_yaw = float(np.max(yaw))
    max_pitch = float(np.max(pitch))
    max_total = float(max(max_yaw, max_pitch))
    return max_yaw, max_pitch, max_total


def evaluate_stagewise(
    *,
    horizontal_model_path: Path,
    vertical_model_path: Path,
    horizontal_env_config_path: Path,
    vertical_env_config_path: Path,
    eval_tag: str,
    episodes: int,
    seed: int,
    k_damp: float,
) -> dict[str, Any]:
    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(horizontal_env_config_path)
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(vertical_env_config_path)

    out_dir = PROJECT_ROOT / "store/eval/overall" / eval_tag
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    h_env = HorizontalRocketEnv()
    v_env = VerticalRocketEnv(require_dataset=False)
    _set_env_k_damp(h_env, float(k_damp))
    _set_env_k_damp(v_env, float(k_damp))

    h_model = SAC.load(str(horizontal_model_path))
    v_model = PPO.load(str(vertical_model_path))

    target_pos = v_env.vertical_task.target_position
    target_vel = v_env.vertical_task.target_velocity
    target_state = np.concatenate([target_pos, np.zeros(11, dtype=np.float64)])

    rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    failure_counter: Counter[str] = Counter()
    first_success_combined: list[dict[str, Any]] | None = None
    first_success_init: np.ndarray | None = None
    first_success_terminal: np.ndarray | None = None

    for ep in range(int(episodes)):
        ep_seed = int(seed + ep)
        h_roll = _single_rollout_horizontal(h_env, h_model, ep_seed)
        h_ok = bool(h_roll["info"].get("success", False))
        if not h_ok:
            reason = "horizontal:" + str(
                h_roll["info"].get("failure_reason") or h_roll["info"].get("raw_failure_reason") or "unknown"
            )
            failure_counter[reason] += 1
            rows.append(
                {
                    "episode": int(ep + 1),
                    "reward": float(h_roll["episode_reward"]),
                    "success": False,
                    "failure_reason": reason,
                    "horizontal_success": False,
                    "vertical_success": False,
                    "horizontal_steps": int(len(h_roll["trajectory_rows"])),
                    "vertical_steps": 0,
                    "k_damp": float(k_damp),
                }
            )
            results.append({"success": False})
            continue

        h_rows = list(h_roll["trajectory_rows"])
        if not h_rows:
            reason = "horizontal:empty_trajectory"
            failure_counter[reason] += 1
            rows.append(
                {
                    "episode": int(ep + 1),
                    "reward": float(h_roll["episode_reward"]),
                    "success": False,
                    "failure_reason": reason,
                    "horizontal_success": False,
                    "vertical_success": False,
                    "horizontal_steps": 0,
                    "vertical_steps": 0,
                    "k_damp": float(k_damp),
                }
            )
            results.append({"success": False})
            continue

        sample = _row_to_vertical_sample(h_rows[-1])
        v_roll = _single_rollout_vertical_from_sample(v_env, v_model, sample=sample, seed=ep_seed + 100000)
        v_info = v_roll["info"]
        v_ok = bool(v_info.get("success", False))
        if not v_ok:
            reason = "vertical:" + str(v_info.get("failure_reason") or v_info.get("raw_failure_reason") or "unknown")
            failure_counter[reason] += 1
        else:
            reason = "success"

        terminal_state = np.asarray(v_info.get("state_vector", np.zeros(14, dtype=np.float64)), dtype=np.float64)
        terminal_euler = np.asarray(v_info.get("euler_deg", [0.0, -90.0, 0.0]), dtype=np.float64)
        max_yaw_deg, max_pitch_deg, max_total_deg = _vertical_tvc_stats_deg(v_roll["trajectory_rows"])

        rows.append(
            {
                "episode": int(ep + 1),
                "reward": float(h_roll["episode_reward"] + v_roll["episode_reward"]),
                "success": bool(v_ok),
                "failure_reason": reason,
                "horizontal_success": True,
                "vertical_success": bool(v_ok),
                "terminal_position_error": terminal_position_error(terminal_state, target_state),
                "terminal_velocity_error": terminal_velocity_error(terminal_state, target_vel),
                "terminal_attitude_error": terminal_attitude_error(terminal_euler, target_theta_deg=-90.0),
                "terminal_angular_rate": terminal_angular_rate(terminal_state),
                "fuel_consumption": fuel_consumption(float(h_roll["initial_state_vector"][13]), float(terminal_state[13])),
                "terminal_x": float(terminal_state[0]),
                "terminal_y": float(terminal_state[1]),
                "terminal_z": float(terminal_state[2]),
                "terminal_vx": float(terminal_state[3]),
                "terminal_vy": float(terminal_state[4]),
                "terminal_vz": float(terminal_state[5]),
                "terminal_psi": float(terminal_euler[0]),
                "terminal_theta": float(terminal_euler[1]),
                "terminal_gamma": float(terminal_euler[2]),
                "vertical_max_abs_yaw_deg": float(max_yaw_deg),
                "vertical_max_abs_pitch_deg": float(max_pitch_deg),
                "vertical_max_abs_tvc_deg": float(max_total_deg),
                "horizontal_steps": int(len(h_rows)),
                "vertical_steps": int(len(v_roll["trajectory_rows"])),
                "k_damp": float(k_damp),
            }
        )
        results.append({"success": bool(v_ok)})

        if v_ok and first_success_combined is None:
            offset = float(h_rows[-1]["time"]) + float(h_env.env_cfg.dt * h_env.env_cfg.frame_skip)
            v_shifted: list[dict[str, Any]] = []
            for rr in v_roll["trajectory_rows"]:
                rc = dict(rr)
                rc["time"] = float(rc.get("time", 0.0)) + offset
                v_shifted.append(rc)
            first_success_combined = h_rows + v_shifted
            first_success_init = np.asarray(h_roll["initial_state_vector"], dtype=np.float64)
            first_success_terminal = terminal_state.copy()

    ep_df = pd.DataFrame(rows)
    ep_df.to_csv(out_dir / "episode_metrics.csv", index=False)
    success_rate = compute_success_rate(results)
    summary = collect_metrics(
        success_rate=float(success_rate),
        pos_err=float(ep_df["terminal_position_error"].mean()) if "terminal_position_error" in ep_df else 999.0,
        vel_err=float(ep_df["terminal_velocity_error"].mean()) if "terminal_velocity_error" in ep_df else 999.0,
        att_err=float(ep_df["terminal_attitude_error"].mean()) if "terminal_attitude_error" in ep_df else 999.0,
        omega_norm=float(ep_df["terminal_angular_rate"].mean()) if "terminal_angular_rate" in ep_df else 999.0,
        fuel_used=float(ep_df["fuel_consumption"].mean()) if "fuel_consumption" in ep_df else 999.0,
        k_damp=float(k_damp),
    )
    success_df = ep_df[ep_df["success"] == True] if not ep_df.empty else ep_df  # noqa: E712
    summary.update(
        {
            "episodes": int(episodes),
            "seed": int(seed),
            "horizontal_model_path": str(horizontal_model_path),
            "vertical_model_path": str(vertical_model_path),
            "horizontal_env_config_path": str(horizontal_env_config_path),
            "vertical_env_config_path": str(vertical_env_config_path),
            "failure_counts": {str(k): int(v) for k, v in failure_counter.items()},
            "vertical_max_abs_tvc_deg_mean_success": float(success_df["vertical_max_abs_tvc_deg"].mean())
            if (not success_df.empty and "vertical_max_abs_tvc_deg" in success_df)
            else 999.0,
            "vertical_max_abs_tvc_deg_p95_success": float(np.percentile(success_df["vertical_max_abs_tvc_deg"], 95))
            if (not success_df.empty and "vertical_max_abs_tvc_deg" in success_df)
            else 999.0,
            "vertical_max_abs_tvc_deg_max_success": float(success_df["vertical_max_abs_tvc_deg"].max())
            if (not success_df.empty and "vertical_max_abs_tvc_deg" in success_df)
            else 999.0,
        }
    )
    pd.DataFrame([summary]).to_csv(out_dir / "metrics.csv", index=False)
    save_report(summary, out_dir, title="Overall Stagewise Evaluation")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "episodes": int(episodes),
                "seed": int(seed),
                "k_damp": float(k_damp),
                "horizontal_model_path": str(horizontal_model_path),
                "vertical_model_path": str(vertical_model_path),
                "horizontal_env_config_path": str(horizontal_env_config_path),
                "vertical_env_config_path": str(vertical_env_config_path),
                "stitch_mode": "stagewise_training_method",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if first_success_combined is not None:
        success_csv = write_trajectory_csv(first_success_combined, out_dir / "success_case_trajectory.csv")
        plot_trajectory_3d(success_csv, fig_dir / "success_case_3d.png")
        plot_state(success_csv, fig_dir / "success_case_state.png")
        plot_action_chain(success_csv, fig_dir / "success_case_action_chain.png", combine_gimbal=True, real_scale=True)
        plot_mass(success_csv, fig_dir / "success_case_mass.png")
    if first_success_init is not None and first_success_terminal is not None:
        (out_dir / "success_case_init_terminal.json").write_text(
            json.dumps(
                {
                    "initial_state_vector": first_success_init.tolist(),
                    "terminal_state_vector": first_success_terminal.tolist(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    h_env.close()
    v_env.close()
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
        "--horizontal-env-config-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/horizontal_env_config.yaml",
    )
    parser.add_argument(
        "--vertical-env-config-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/vertical_env_config.yaml",
    )
    parser.add_argument("--eval-tag", type=str, default="strategy_a_stagewise_eval")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=940000)
    parser.add_argument("--k-damp", type=float, default=1.0)
    args = parser.parse_args()

    summary = evaluate_stagewise(
        horizontal_model_path=args.horizontal_model_path,
        vertical_model_path=args.vertical_model_path,
        horizontal_env_config_path=args.horizontal_env_config_path,
        vertical_env_config_path=args.vertical_env_config_path,
        eval_tag=args.eval_tag,
        episodes=args.episodes,
        seed=args.seed,
        k_damp=args.k_damp,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
