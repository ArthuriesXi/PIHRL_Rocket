"""Run crosswind robustness evaluation for strategy A."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC

from env.core.constants import PROJECT_ROOT
from env.gym_envs.horizontal_env import HorizontalRocketEnv
from env.gym_envs.vertical_env import VerticalRocketEnv
from env.sampling.wind import wind_vector
from eval.evaluate_overall_stagewise import (
    _row_to_vertical_sample,
    _set_env_k_damp,
    _single_rollout_horizontal,
    _single_rollout_vertical_from_sample,
)
from eval.metrics import (
    fuel_consumption,
    terminal_angular_rate,
    terminal_attitude_error,
    terminal_position_error,
    terminal_velocity_error,
)
from experiment.crosswind.summarize_crosswind import render_success_heatmap
from experiment.crosswind.wind_cases import load_wind_cases


class _ZeroPolicy:
    """Stateless guidance-only policy: always output zero residual action."""

    def __init__(self, action_dim: int = 3):
        self._action_dim = int(max(1, action_dim))

    def predict(self, _obs: Any, deterministic: bool = True) -> tuple[np.ndarray, None]:
        _ = deterministic
        return np.zeros(self._action_dim, dtype=np.float32), None


def _set_env_pure_guidance(env: HorizontalRocketEnv | VerticalRocketEnv) -> None:
    """Match the compare-case pure-guidance setup: keep only project u_base."""
    env.env_cfg.guidance_blend_initial = 1.0
    env.env_cfg.guidance_blend_final = 1.0
    env.env_cfg.residual_gain_initial = 0.0
    env.env_cfg.residual_gain_final = 0.0
    env.env_cfg.policy_total_mix_initial = 0.0
    env.env_cfg.policy_total_mix_final = 0.0
    env.env_cfg.policy_output_total_mix = 0.0
    env.env_cfg.blend_anneal_episodes = 1

    env.env_raw_cfg.setdefault("control", {})
    env.env_raw_cfg["control"]["guidance_blend_initial"] = 1.0
    env.env_raw_cfg["control"]["guidance_blend_final"] = 1.0
    env.env_raw_cfg["control"]["residual_gain_initial"] = 0.0
    env.env_raw_cfg["control"]["residual_gain_final"] = 0.0
    env.env_raw_cfg["control"]["policy_total_mix_initial"] = 0.0
    env.env_raw_cfg["control"]["policy_total_mix_final"] = 0.0
    env.env_raw_cfg["control"]["policy_output_total_mix"] = 0.0
    env.env_raw_cfg["control"]["blend_anneal_episodes"] = 1


def _load_strategy_config(strategy_json_path: Path) -> dict[str, Any]:
    data = json.loads(strategy_json_path.read_text(encoding="utf-8"))
    required = [
        "horizontal_model_path",
        "vertical_model_path",
        "horizontal_env_config_path",
        "vertical_env_config_path",
    ]
    for key in required:
        if key not in data:
            raise KeyError(f"Missing required key in strategy json: {key}")
        path = Path(str(data[key]))
        data[key] = str(path if path.is_absolute() else PROJECT_ROOT / path)
    return data


def _safe_mean(values: pd.Series, default: float = 999.0) -> float:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(arr)
    if not np.any(mask):
        return float(default)
    return float(np.mean(arr[mask]))


def _failure_counts_to_text(counter: Counter[str]) -> str:
    if not counter:
        return ""
    parts = [f"{k}:{int(v)}" for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ";".join(parts)


def _set_wind_for_envs(
    h_env: HorizontalRocketEnv,
    v_env: VerticalRocketEnv,
    wind_xyz: np.ndarray,
) -> None:
    wind_tuple = tuple(float(v) for v in wind_xyz.tolist())
    h_env.wind_inertial = np.asarray(wind_tuple, dtype=np.float64)
    v_env.wind_inertial = np.asarray(wind_tuple, dtype=np.float64)
    h_env.env_cfg.wind_inertial = wind_tuple
    v_env.env_cfg.wind_inertial = wind_tuple
    h_env.env_raw_cfg.setdefault("control", {})
    v_env.env_raw_cfg.setdefault("control", {})
    h_env.env_raw_cfg["control"]["wind_inertial"] = list(wind_tuple)
    v_env.env_raw_cfg["control"]["wind_inertial"] = list(wind_tuple)


def _normalize_state_vector(raw: Any) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size < 14:
        arr = np.pad(arr, (0, 14 - arr.size), constant_values=np.nan)
    return arr[:14]


def _normalize_euler_deg(raw: Any) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        arr = np.pad(arr, (0, 3 - arr.size), constant_values=np.nan)
    return arr[:3]


def _evaluate_pure_guidance_case_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one wind case with the same pure-guidance method as compare scripts."""
    horizontal_env_config_path = Path(payload["horizontal_env_config_path"])
    vertical_env_config_path = Path(payload["vertical_env_config_path"])
    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(horizontal_env_config_path)
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(vertical_env_config_path)

    speed = float(payload["speed"])
    direction = float(payload["direction"])
    case_index = int(payload["case_index"])
    case_name = str(payload["case_name"])
    episodes_per_case = int(payload["episodes_per_case"])
    seed = int(payload["seed"])
    k_damp = float(payload["k_damp"])

    h_env = HorizontalRocketEnv()
    v_env = VerticalRocketEnv(require_dataset=False)
    _set_env_k_damp(h_env, k_damp)
    _set_env_k_damp(v_env, k_damp)
    _set_env_pure_guidance(h_env)
    _set_env_pure_guidance(v_env)

    h_model: Any = _ZeroPolicy(action_dim=3)
    v_model: Any = _ZeroPolicy(action_dim=3)

    wind_xyz = wind_vector(speed, direction)
    _set_wind_for_envs(h_env, v_env, wind_xyz)

    target_pos = v_env.vertical_task.target_position
    target_vel = v_env.vertical_task.target_velocity
    target_state = np.concatenate([target_pos, np.zeros(11, dtype=np.float64)])

    episode_rows: list[dict[str, Any]] = []
    case_failure_counter: Counter[str] = Counter()

    try:
        for ep in range(episodes_per_case):
            ep_seed = int(seed + ep)
            h_roll = _single_rollout_horizontal(h_env, h_model, ep_seed)
            h_ok = bool(h_roll["info"].get("success", False))
            h_rows = list(h_roll["trajectory_rows"])

            success = False
            vertical_success = False
            failure_reason = ""
            vertical_steps = 0
            reward_total = float(h_roll["episode_reward"])

            terminal_state = np.full(14, np.nan, dtype=np.float64)
            terminal_euler = np.full(3, np.nan, dtype=np.float64)
            pos_err = np.nan
            vel_err = np.nan
            att_err = np.nan
            omega_err = np.nan
            fuel_used = np.nan

            if not h_ok:
                failure_reason = "horizontal:" + str(
                    h_roll["info"].get("failure_reason") or h_roll["info"].get("raw_failure_reason") or "unknown"
                )
            elif not h_rows:
                failure_reason = "horizontal:empty_trajectory"
            else:
                sample = _row_to_vertical_sample(h_rows[-1])
                v_roll = _single_rollout_vertical_from_sample(
                    v_env,
                    v_model,
                    sample=sample,
                    seed=ep_seed + 100000,
                )
                v_info = v_roll["info"]
                vertical_steps = int(len(v_roll["trajectory_rows"]))
                reward_total += float(v_roll["episode_reward"])
                vertical_success = bool(v_info.get("success", False))
                success = bool(vertical_success)
                if success:
                    failure_reason = "success"
                else:
                    failure_reason = "vertical:" + str(
                        v_info.get("failure_reason") or v_info.get("raw_failure_reason") or "unknown"
                    )

                terminal_state = _normalize_state_vector(v_info.get("state_vector", []))
                terminal_euler = _normalize_euler_deg(v_info.get("euler_deg", []))
                if np.all(np.isfinite(terminal_state[:6])) and np.all(np.isfinite(target_vel)):
                    pos_err = terminal_position_error(terminal_state, target_state)
                    vel_err = terminal_velocity_error(terminal_state, target_vel)
                if np.all(np.isfinite(terminal_euler)):
                    att_err = terminal_attitude_error(terminal_euler, target_theta_deg=-90.0)
                if np.all(np.isfinite(terminal_state[10:13])):
                    omega_err = terminal_angular_rate(terminal_state)

                init_state = np.asarray(h_roll["initial_state_vector"], dtype=np.float64).reshape(-1)
                if init_state.size > 13 and np.isfinite(init_state[13]) and np.isfinite(terminal_state[13]):
                    fuel_used = fuel_consumption(float(init_state[13]), float(terminal_state[13]))

            case_failure_counter[failure_reason] += 1
            episode_rows.append(
                {
                    "case_index": int(case_index),
                    "case_name": case_name,
                    "wind_speed": float(speed),
                    "wind_direction_deg": float(direction),
                    "wind_x": float(wind_xyz[0]),
                    "wind_y": float(wind_xyz[1]),
                    "wind_z": float(wind_xyz[2]),
                    "episode_in_case": int(ep + 1),
                    "seed": int(ep_seed),
                    "success": bool(success),
                    "horizontal_success": bool(h_ok),
                    "vertical_success": bool(vertical_success),
                    "failure_reason": str(failure_reason),
                    "reward_total": float(reward_total),
                    "horizontal_steps": int(len(h_rows)),
                    "vertical_steps": int(vertical_steps),
                    "terminal_position_error": float(pos_err) if np.isfinite(pos_err) else np.nan,
                    "terminal_velocity_error": float(vel_err) if np.isfinite(vel_err) else np.nan,
                    "terminal_attitude_error": float(att_err) if np.isfinite(att_err) else np.nan,
                    "terminal_angular_rate": float(omega_err) if np.isfinite(omega_err) else np.nan,
                    "fuel_consumption": float(fuel_used) if np.isfinite(fuel_used) else np.nan,
                    "terminal_x": float(terminal_state[0]) if np.isfinite(terminal_state[0]) else np.nan,
                    "terminal_y": float(terminal_state[1]) if np.isfinite(terminal_state[1]) else np.nan,
                    "terminal_z": float(terminal_state[2]) if np.isfinite(terminal_state[2]) else np.nan,
                    "terminal_vx": float(terminal_state[3]) if np.isfinite(terminal_state[3]) else np.nan,
                    "terminal_vy": float(terminal_state[4]) if np.isfinite(terminal_state[4]) else np.nan,
                    "terminal_vz": float(terminal_state[5]) if np.isfinite(terminal_state[5]) else np.nan,
                    "terminal_psi": float(terminal_euler[0]) if np.isfinite(terminal_euler[0]) else np.nan,
                    "terminal_theta": float(terminal_euler[1]) if np.isfinite(terminal_euler[1]) else np.nan,
                    "terminal_gamma": float(terminal_euler[2]) if np.isfinite(terminal_euler[2]) else np.nan,
                    "k_damp": float(k_damp),
                }
            )
    finally:
        h_env.close()
        v_env.close()

    case_df = pd.DataFrame(episode_rows)
    case_success_rate = float(case_df["success"].astype(np.float64).mean()) if not case_df.empty else 0.0
    case_row = {
        "case_index": int(case_index),
        "case_name": case_name,
        "wind_speed": float(speed),
        "wind_direction_deg": float(direction),
        "wind_x": float(wind_xyz[0]),
        "wind_y": float(wind_xyz[1]),
        "wind_z": float(wind_xyz[2]),
        "episodes": int(len(case_df)),
        "success_count": int(case_df["success"].sum()) if not case_df.empty else 0,
        "success_rate": float(case_success_rate),
        "terminal_position_error_mean": _safe_mean(case_df["terminal_position_error"]),
        "terminal_velocity_error_mean": _safe_mean(case_df["terminal_velocity_error"]),
        "terminal_attitude_error_mean": _safe_mean(case_df["terminal_attitude_error"]),
        "terminal_angular_rate_mean": _safe_mean(case_df["terminal_angular_rate"]),
        "fuel_consumption_mean": _safe_mean(case_df["fuel_consumption"]),
        "k_damp": float(k_damp),
        "failure_counts": _failure_counts_to_text(case_failure_counter),
    }
    return {
        "case_index": int(case_index),
        "episode_rows": episode_rows,
        "case_row": case_row,
        "failure_counts": {str(k): int(v) for k, v in case_failure_counter.items()},
    }


def _run_pure_guidance_crosswind_parallel(
    *,
    strategy_json_path: Path,
    out_dir: Path,
    fig_dir: Path,
    horizontal_model_path: Path,
    vertical_model_path: Path,
    horizontal_env_config_path: Path,
    vertical_env_config_path: Path,
    episodes_per_case: int,
    seed: int,
    k_damp: float,
    speeds: list[float],
    directions_deg: list[float],
    workers: int,
) -> dict[str, Any]:
    total_cases = int(len(speeds) * len(directions_deg))
    worker_count = int(max(1, min(int(workers), total_cases)))
    payloads: list[dict[str, Any]] = []
    case_index = 0
    for speed in speeds:
        for direction in directions_deg:
            case_index += 1
            payloads.append(
                {
                    "case_index": int(case_index),
                    "case_name": f"v{float(speed):.2f}_d{float(direction):.1f}",
                    "speed": float(speed),
                    "direction": float(direction),
                    "episodes_per_case": int(episodes_per_case),
                    "seed": int(seed),
                    "k_damp": float(k_damp),
                    "horizontal_env_config_path": str(horizontal_env_config_path),
                    "vertical_env_config_path": str(vertical_env_config_path),
                }
            )

    print(f"[crosswind] pure-guidance parallel workers={worker_count} cases={total_cases}")
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(_evaluate_pure_guidance_case_worker, payload) for payload in payloads]
        for future in as_completed(futures):
            result = future.result()
            row = result["case_row"]
            print(
                f"[crosswind] case {int(row['case_index']):02d}/{total_cases:02d} "
                f"speed={float(row['wind_speed']):.2f}m/s direction={float(row['wind_direction_deg']):.1f}deg "
                f"-> success_rate={float(row['success_rate']) * 100.0:.1f}% "
                f"({int(row['success_count'])}/{int(row['episodes'])})"
            )
            results.append(result)

    results.sort(key=lambda item: int(item["case_index"]))
    episode_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    global_failure_counter: Counter[str] = Counter()
    for result in results:
        episode_rows.extend(result["episode_rows"])
        case_rows.append(result["case_row"])
        global_failure_counter.update({str(k): int(v) for k, v in result["failure_counts"].items()})

    episode_df = pd.DataFrame(episode_rows)
    case_df = pd.DataFrame(case_rows)
    episode_csv = out_dir / "episode_metrics.csv"
    case_csv = out_dir / "case_metrics.csv"
    episode_df.to_csv(episode_csv, index=False)
    case_df.to_csv(case_csv, index=False)

    matrix_df = (
        case_df.pivot(index="wind_speed", columns="wind_direction_deg", values="success_rate")
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    matrix_path = out_dir / "success_rate_matrix.csv"
    matrix_df.to_csv(matrix_path, index=True)

    heatmap_info = render_success_heatmap(
        case_metrics_csv=case_csv,
        output_dir=fig_dir,
        title="",
        value_col="success_rate",
    )

    overall_success_rate = float(episode_df["success"].astype(np.float64).mean()) if not episode_df.empty else 0.0
    summary = {
        "mode": "overall_stagewise_pure_guidance_crosswind",
        "control_mode": "pure_guidance_compare_method_u_base_only",
        "pure_guidance": True,
        "parallel": True,
        "workers": int(worker_count),
        "strategy_json_path": str(strategy_json_path),
        "episodes_per_case": int(episodes_per_case),
        "total_cases": int(total_cases),
        "total_episodes": int(len(episode_df)),
        "seed_base": int(seed),
        "k_damp": float(k_damp),
        "horizontal_model_path": str(horizontal_model_path),
        "vertical_model_path": str(vertical_model_path),
        "horizontal_env_config_path": str(horizontal_env_config_path),
        "vertical_env_config_path": str(vertical_env_config_path),
        "speeds": [float(v) for v in speeds],
        "directions_deg": [float(v) for v in directions_deg],
        "overall_success_rate": float(overall_success_rate),
        "failure_counts": {str(k): int(v) for k, v in sorted(global_failure_counter.items())},
        "output_dir": str(out_dir),
        "episode_metrics_csv": str(episode_csv),
        "case_metrics_csv": str(case_csv),
        "success_rate_matrix_csv": str(matrix_path),
        "heatmap_path": heatmap_info["heatmap_path"],
        "heatmap_dense_csv": heatmap_info["dense_grid_csv_path"],
        "heatmap_note": heatmap_info["note"],
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "strategy_json_path": str(strategy_json_path),
                "pure_guidance": True,
                "compare_method": True,
                "parallel": True,
                "workers": int(worker_count),
                "episodes_per_case": int(episodes_per_case),
                "seed_base": int(seed),
                "k_damp": float(k_damp),
                "speeds": [float(v) for v in speeds],
                "directions_deg": [float(v) for v in directions_deg],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def run_crosswind_strategy_a(
    *,
    strategy_json_path: Path,
    eval_tag: str,
    episodes_per_case: int,
    seed: int,
    k_damp: float,
    speeds: list[float],
    directions_deg: list[float],
    pure_guidance: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    strategy = _load_strategy_config(strategy_json_path)
    horizontal_model_path = Path(strategy["horizontal_model_path"])
    vertical_model_path = Path(strategy["vertical_model_path"])
    horizontal_env_config_path = Path(strategy["horizontal_env_config_path"])
    vertical_env_config_path = Path(strategy["vertical_env_config_path"])

    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(horizontal_env_config_path)
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(vertical_env_config_path)

    out_dir = PROJECT_ROOT / "store/eval/overall" / eval_tag
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if pure_guidance and int(workers) > 1:
        return _run_pure_guidance_crosswind_parallel(
            strategy_json_path=strategy_json_path,
            out_dir=out_dir,
            fig_dir=fig_dir,
            horizontal_model_path=horizontal_model_path,
            vertical_model_path=vertical_model_path,
            horizontal_env_config_path=horizontal_env_config_path,
            vertical_env_config_path=vertical_env_config_path,
            episodes_per_case=int(episodes_per_case),
            seed=int(seed),
            k_damp=float(k_damp),
            speeds=[float(v) for v in speeds],
            directions_deg=[float(v) for v in directions_deg],
            workers=int(workers),
        )

    h_env = HorizontalRocketEnv()
    v_env = VerticalRocketEnv(require_dataset=False)
    _set_env_k_damp(h_env, float(k_damp))
    _set_env_k_damp(v_env, float(k_damp))

    if pure_guidance:
        _set_env_pure_guidance(h_env)
        _set_env_pure_guidance(v_env)
        h_model: Any = _ZeroPolicy(action_dim=3)
        v_model: Any = _ZeroPolicy(action_dim=3)
    else:
        h_model = SAC.load(str(horizontal_model_path))
        v_model = PPO.load(str(vertical_model_path))

    target_pos = v_env.vertical_task.target_position
    target_vel = v_env.vertical_task.target_velocity
    target_state = np.concatenate([target_pos, np.zeros(11, dtype=np.float64)])

    episode_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    global_failure_counter: Counter[str] = Counter()

    total_cases = int(len(speeds) * len(directions_deg))
    case_counter = 0

    for speed in speeds:
        for direction in directions_deg:
            case_counter += 1
            case_name = f"v{float(speed):.2f}_d{float(direction):.1f}"
            wind_xyz = wind_vector(float(speed), float(direction))
            _set_wind_for_envs(h_env, v_env, wind_xyz)

            case_failure_counter: Counter[str] = Counter()
            case_episode_start = len(episode_rows)

            print(
                f"[crosswind] case {case_counter:02d}/{total_cases:02d} "
                f"speed={float(speed):.2f}m/s direction={float(direction):.1f}deg"
            )

            for ep in range(int(episodes_per_case)):
                ep_seed = int(seed + ep)
                h_roll = _single_rollout_horizontal(h_env, h_model, ep_seed)
                h_ok = bool(h_roll["info"].get("success", False))
                h_rows = list(h_roll["trajectory_rows"])

                success = False
                vertical_success = False
                failure_reason = ""
                vertical_steps = 0
                reward_total = float(h_roll["episode_reward"])

                terminal_state = np.full(14, np.nan, dtype=np.float64)
                terminal_euler = np.full(3, np.nan, dtype=np.float64)
                pos_err = np.nan
                vel_err = np.nan
                att_err = np.nan
                omega_err = np.nan
                fuel_used = np.nan

                if not h_ok:
                    failure_reason = "horizontal:" + str(
                        h_roll["info"].get("failure_reason") or h_roll["info"].get("raw_failure_reason") or "unknown"
                    )
                elif not h_rows:
                    failure_reason = "horizontal:empty_trajectory"
                else:
                    sample = _row_to_vertical_sample(h_rows[-1])
                    v_roll = _single_rollout_vertical_from_sample(
                        v_env,
                        v_model,
                        sample=sample,
                        seed=ep_seed + 100000,
                    )
                    v_info = v_roll["info"]
                    vertical_steps = int(len(v_roll["trajectory_rows"]))
                    reward_total += float(v_roll["episode_reward"])
                    vertical_success = bool(v_info.get("success", False))
                    success = bool(vertical_success)
                    if success:
                        failure_reason = "success"
                    else:
                        failure_reason = "vertical:" + str(
                            v_info.get("failure_reason") or v_info.get("raw_failure_reason") or "unknown"
                        )

                    terminal_state = _normalize_state_vector(v_info.get("state_vector", []))
                    terminal_euler = _normalize_euler_deg(v_info.get("euler_deg", []))
                    if np.all(np.isfinite(terminal_state[:6])) and np.all(np.isfinite(target_vel)):
                        pos_err = terminal_position_error(terminal_state, target_state)
                        vel_err = terminal_velocity_error(terminal_state, target_vel)
                    if np.all(np.isfinite(terminal_euler)):
                        att_err = terminal_attitude_error(terminal_euler, target_theta_deg=-90.0)
                    if np.all(np.isfinite(terminal_state[10:13])):
                        omega_err = terminal_angular_rate(terminal_state)

                    init_state = np.asarray(h_roll["initial_state_vector"], dtype=np.float64).reshape(-1)
                    if init_state.size > 13 and np.isfinite(init_state[13]) and np.isfinite(terminal_state[13]):
                        fuel_used = fuel_consumption(float(init_state[13]), float(terminal_state[13]))

                case_failure_counter[failure_reason] += 1
                global_failure_counter[failure_reason] += 1

                episode_rows.append(
                    {
                        "case_index": int(case_counter),
                        "case_name": case_name,
                        "wind_speed": float(speed),
                        "wind_direction_deg": float(direction),
                        "wind_x": float(wind_xyz[0]),
                        "wind_y": float(wind_xyz[1]),
                        "wind_z": float(wind_xyz[2]),
                        "episode_in_case": int(ep + 1),
                        "seed": int(ep_seed),
                        "success": bool(success),
                        "horizontal_success": bool(h_ok),
                        "vertical_success": bool(vertical_success),
                        "failure_reason": str(failure_reason),
                        "reward_total": float(reward_total),
                        "horizontal_steps": int(len(h_rows)),
                        "vertical_steps": int(vertical_steps),
                        "terminal_position_error": float(pos_err) if np.isfinite(pos_err) else np.nan,
                        "terminal_velocity_error": float(vel_err) if np.isfinite(vel_err) else np.nan,
                        "terminal_attitude_error": float(att_err) if np.isfinite(att_err) else np.nan,
                        "terminal_angular_rate": float(omega_err) if np.isfinite(omega_err) else np.nan,
                        "fuel_consumption": float(fuel_used) if np.isfinite(fuel_used) else np.nan,
                        "terminal_x": float(terminal_state[0]) if np.isfinite(terminal_state[0]) else np.nan,
                        "terminal_y": float(terminal_state[1]) if np.isfinite(terminal_state[1]) else np.nan,
                        "terminal_z": float(terminal_state[2]) if np.isfinite(terminal_state[2]) else np.nan,
                        "terminal_vx": float(terminal_state[3]) if np.isfinite(terminal_state[3]) else np.nan,
                        "terminal_vy": float(terminal_state[4]) if np.isfinite(terminal_state[4]) else np.nan,
                        "terminal_vz": float(terminal_state[5]) if np.isfinite(terminal_state[5]) else np.nan,
                        "terminal_psi": float(terminal_euler[0]) if np.isfinite(terminal_euler[0]) else np.nan,
                        "terminal_theta": float(terminal_euler[1]) if np.isfinite(terminal_euler[1]) else np.nan,
                        "terminal_gamma": float(terminal_euler[2]) if np.isfinite(terminal_euler[2]) else np.nan,
                        "k_damp": float(k_damp),
                    }
                )

            case_df = pd.DataFrame(episode_rows[case_episode_start:])
            case_success_rate = float(case_df["success"].astype(np.float64).mean()) if not case_df.empty else 0.0
            case_rows.append(
                {
                    "case_index": int(case_counter),
                    "case_name": case_name,
                    "wind_speed": float(speed),
                    "wind_direction_deg": float(direction),
                    "wind_x": float(wind_xyz[0]),
                    "wind_y": float(wind_xyz[1]),
                    "wind_z": float(wind_xyz[2]),
                    "episodes": int(len(case_df)),
                    "success_count": int(case_df["success"].sum()) if not case_df.empty else 0,
                    "success_rate": float(case_success_rate),
                    "terminal_position_error_mean": _safe_mean(case_df["terminal_position_error"]),
                    "terminal_velocity_error_mean": _safe_mean(case_df["terminal_velocity_error"]),
                    "terminal_attitude_error_mean": _safe_mean(case_df["terminal_attitude_error"]),
                    "terminal_angular_rate_mean": _safe_mean(case_df["terminal_angular_rate"]),
                    "fuel_consumption_mean": _safe_mean(case_df["fuel_consumption"]),
                    "k_damp": float(k_damp),
                    "failure_counts": _failure_counts_to_text(case_failure_counter),
                }
            )

            print(
                f"[crosswind] -> success_rate={case_success_rate * 100.0:.1f}% "
                f"({int(case_df['success'].sum())}/{int(len(case_df))})"
            )

    episode_df = pd.DataFrame(episode_rows)
    case_df = pd.DataFrame(case_rows)
    episode_csv = out_dir / "episode_metrics.csv"
    case_csv = out_dir / "case_metrics.csv"
    episode_df.to_csv(episode_csv, index=False)
    case_df.to_csv(case_csv, index=False)

    matrix_df = (
        case_df.pivot(index="wind_speed", columns="wind_direction_deg", values="success_rate")
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    matrix_df.to_csv(out_dir / "success_rate_matrix.csv", index=True)

    heatmap_info = render_success_heatmap(
        case_metrics_csv=case_csv,
        output_dir=fig_dir,
        title="",
        value_col="success_rate",
    )

    overall_success_rate = float(episode_df["success"].astype(np.float64).mean()) if not episode_df.empty else 0.0
    summary = {
        "mode": ("overall_stagewise_pure_guidance_crosswind" if pure_guidance else "overall_stagewise_strategy_A_crosswind"),
        "control_mode": (
            "pure_guidance_compare_method_u_base_only"
            if pure_guidance
            else "strategy_A_policy_residual"
        ),
        "pure_guidance": bool(pure_guidance),
        "strategy_json_path": str(strategy_json_path),
        "episodes_per_case": int(episodes_per_case),
        "total_cases": int(total_cases),
        "total_episodes": int(len(episode_df)),
        "seed_base": int(seed),
        "k_damp": float(k_damp),
        "horizontal_model_path": str(horizontal_model_path),
        "vertical_model_path": str(vertical_model_path),
        "horizontal_env_config_path": str(horizontal_env_config_path),
        "vertical_env_config_path": str(vertical_env_config_path),
        "speeds": [float(v) for v in speeds],
        "directions_deg": [float(v) for v in directions_deg],
        "overall_success_rate": float(overall_success_rate),
        "failure_counts": {str(k): int(v) for k, v in sorted(global_failure_counter.items())},
        "output_dir": str(out_dir),
        "episode_metrics_csv": str(episode_csv),
        "case_metrics_csv": str(case_csv),
        "success_rate_matrix_csv": str(out_dir / "success_rate_matrix.csv"),
        "heatmap_path": heatmap_info["heatmap_path"],
        "heatmap_dense_csv": heatmap_info["dense_grid_csv_path"],
        "heatmap_note": heatmap_info["note"],
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "strategy_json_path": str(strategy_json_path),
                "pure_guidance": bool(pure_guidance),
                "episodes_per_case": int(episodes_per_case),
                "seed_base": int(seed),
                "k_damp": float(k_damp),
                "speeds": [float(v) for v in speeds],
                "directions_deg": [float(v) for v in directions_deg],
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
    wind_cfg = load_wind_cases()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy-json-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/overall_strategy_a.json",
    )
    parser.add_argument(
        "--eval-tag",
        type=str,
        default=f"overall_crosswind_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    parser.add_argument(
        "--episodes-per-case",
        type=int,
        default=int(wind_cfg.get("episodes_per_case", 100)),
    )
    parser.add_argument("--seed", type=int, default=int(wind_cfg.get("seed", 123)))
    parser.add_argument("--k-damp", type=float, default=1.0)
    parser.add_argument(
        "--speeds",
        type=float,
        nargs="+",
        default=[float(v) for v in wind_cfg.get("speeds", [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])],
    )
    parser.add_argument(
        "--directions-deg",
        type=float,
        nargs="+",
        default=[float(v) for v in wind_cfg.get("directions_deg", [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])],
    )
    parser.add_argument(
        "--pure-guidance",
        action="store_true",
        help="If set, evaluate guidance-only control (u_res=0, no RL policy residual).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker count for pure-guidance wind cases.",
    )
    args = parser.parse_args()

    summary = run_crosswind_strategy_a(
        strategy_json_path=args.strategy_json_path,
        eval_tag=str(args.eval_tag),
        episodes_per_case=int(args.episodes_per_case),
        seed=int(args.seed),
        k_damp=float(args.k_damp),
        speeds=[float(v) for v in args.speeds],
        directions_deg=[float(v) for v in args.directions_deg],
        pure_guidance=bool(args.pure_guidance),
        workers=int(args.workers),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

