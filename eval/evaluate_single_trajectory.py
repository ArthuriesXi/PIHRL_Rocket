"""Single-trajectory evaluation and reference plotting entrypoint."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC

from env.core.action import ActuatorState
from env.core.constants import PROJECT_ROOT, load_yaml
from env.dynamics.quaternion import quat_to_euler
from env.gym_envs.horizontal_env import HorizontalRocketEnv
from env.gym_envs.overall_env import OverallRocketEnv
from env.gym_envs.vertical_env import VerticalRocketEnv
from env.sampling.wind import wind_vector
from eval.evaluate_horizontal import _set_env_k_damp as _set_horizontal_k_damp
from eval.evaluate_horizontal import _single_rollout as _single_horizontal_rollout
from eval.evaluate_overall_stagewise import _row_to_vertical_sample, _set_env_k_damp
from eval.evaluate_vertical import _set_env_k_damp as _set_vertical_k_damp
from eval.evaluate_vertical import _single_rollout as _single_vertical_rollout
from tools.logging.writer import write_trajectory_csv
from tools.plotting.plot_action_chain import plot_action_chain, plot_action_chain_compare
from tools.plotting.plot_mass import plot_mass, plot_mass_compare
from tools.plotting.plot_state import plot_state
from tools.plotting.plot_trajectory_3d import plot_trajectory_3d, plot_trajectory_3d_compare


DEFAULT_STRATEGY_JSON = PROJECT_ROOT / "store/best/strategy_a/overall_strategy_a.json"
DEFAULT_HORIZONTAL_MODEL = PROJECT_ROOT / "store/best/strategy_a/horizontal_strategy_a_sac.zip"
DEFAULT_VERTICAL_MODEL = PROJECT_ROOT / "store/best/strategy_a/vertical_strategy_a_ppo.zip"
DEFAULT_HORIZONTAL_CONFIG = PROJECT_ROOT / "store/best/strategy_a/horizontal_env_config.yaml"
DEFAULT_VERTICAL_CONFIG = PROJECT_ROOT / "store/best/strategy_a/vertical_env_config.yaml"
DEFAULT_STAGE0_SAMPLES = PROJECT_ROOT / "store/datasets/stage0_initial_samples/samples_20260522_123816.csv"


@dataclass(frozen=True)
class WindDisturbanceConfig:
    """Deterministic lateral wind profile used by reference comparisons."""

    base_speed_mps: float = 8.0
    gust_speed_mps: float = 10.0
    direction_deg: float = 45.0
    start_s: float = 8.0
    end_s: float = 34.0
    period_s: float = 5.0


class _ZeroPolicy:
    """Stateless pure-guidance policy: all residual channels are zero."""

    def __init__(self, action_dim: int = 3):
        self._action_dim = int(action_dim)

    def predict(self, _obs: Any, deterministic: bool = True) -> tuple[np.ndarray, None]:
        _ = deterministic
        return np.zeros(self._action_dim, dtype=np.float32), None


WIND_PROFILE_COLUMNS = [
    "time_global",
    "time_local",
    "wind_x",
    "wind_y",
    "wind_z",
    "wind_speed_mps",
    "phase",
]


def _resolve_project_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_strategy_config(strategy_json_path: Path) -> dict[str, Path]:
    data = json.loads(Path(strategy_json_path).read_text(encoding="utf-8"))
    keys = [
        "horizontal_model_path",
        "vertical_model_path",
        "horizontal_env_config_path",
        "vertical_env_config_path",
    ]
    return {key: _resolve_project_path(data[key]) for key in keys}


def _ensure_vertical_dataset_override() -> str | None:
    """Use the Strategy A stage0 sample file unless the caller already chose one."""
    if os.environ.get("PIHRL_STAGE0_INITIAL_SAMPLES_PATH", "").strip():
        return None
    if DEFAULT_STAGE0_SAMPLES.exists():
        os.environ["PIHRL_STAGE0_INITIAL_SAMPLES_PATH"] = str(DEFAULT_STAGE0_SAMPLES)
        return str(DEFAULT_STAGE0_SAMPLES)
    return None


def _set_env_pure_guidance(env: HorizontalRocketEnv | VerticalRocketEnv) -> None:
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


def _close(fig) -> None:
    plt.close(fig)


def _max_steps_for_env(env: HorizontalRocketEnv | VerticalRocketEnv) -> int:
    denom = float(env.env_cfg.dt * env.env_cfg.frame_skip)
    return int(np.ceil(env.env_cfg.max_time / denom)) + 5 if denom > 0.0 else 1000


def _disturbance_speed_mps(t: float, cfg: WindDisturbanceConfig) -> float:
    base = float(cfg.base_speed_mps)
    if float(cfg.end_s) <= float(cfg.start_s):
        return max(0.0, base)
    if t <= float(cfg.start_s) or t >= float(cfg.end_s):
        return max(0.0, base)

    tau = float((t - float(cfg.start_s)) / (float(cfg.end_s) - float(cfg.start_s)))
    gate = float(np.sin(np.pi * np.clip(tau, 0.0, 1.0)))
    phase = float(2.0 * np.pi * (t - float(cfg.start_s)) / max(float(cfg.period_s), 1.0e-3))
    gust = float(cfg.gust_speed_mps) * gate * np.sin(phase)
    return max(0.0, base + gust)


def _wind_vec_at_time(t: float, cfg: WindDisturbanceConfig) -> np.ndarray:
    return wind_vector(speed=_disturbance_speed_mps(t, cfg), direction_deg=float(cfg.direction_deg))


def _apply_wind_for_step(env: HorizontalRocketEnv | VerticalRocketEnv, wind_vec: np.ndarray) -> None:
    wind = np.asarray(wind_vec, dtype=np.float64).reshape(3)
    env.wind_inertial = wind.copy()
    env.env_cfg.wind_inertial = (float(wind[0]), float(wind[1]), float(wind[2]))
    env.env_raw_cfg.setdefault("control", {})
    env.env_raw_cfg["control"]["wind_inertial"] = [float(wind[0]), float(wind[1]), float(wind[2])]


def _write_wind_profile_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    df = pd.DataFrame(rows, columns=WIND_PROFILE_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _rollout_summary(rollout: dict[str, Any]) -> dict[str, Any]:
    info = dict(rollout.get("info", {}))
    success = bool(info.get("success", False))
    reason = "success" if success else str(info.get("failure_reason") or info.get("raw_failure_reason") or "unknown")
    rows = list(rollout.get("trajectory_rows", []))
    return {
        "success": bool(success),
        "failure_reason": reason,
        "episode_reward": float(rollout.get("episode_reward", 0.0)),
        "steps": int(len(rows)),
        "terminal_state_vector": np.asarray(info.get("state_vector", []), dtype=np.float64).reshape(-1).tolist(),
        "terminal_euler_deg": np.asarray(info.get("euler_deg", []), dtype=np.float64).reshape(-1).tolist(),
    }


def _terminal_snapshot(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    last = rows[-1]
    keys = ["time", "x", "y", "z", "vx", "vy", "vz", "psi", "theta", "gamma", "wx", "wy", "wz", "mass", "T_actual"]
    out: dict[str, float] = {}
    for key in keys:
        try:
            out[key] = float(last.get(key, np.nan))
        except Exception:
            out[key] = float("nan")
    return out


def _prepend_t0_row(
    trajectory_rows: list[dict[str, Any]],
    initial_state_vector: np.ndarray,
    k_damp: float,
) -> list[dict[str, Any]]:
    """Add the missing initial point used by paper figures."""
    if not trajectory_rows:
        return trajectory_rows

    first = dict(trajectory_rows[0])
    init = np.asarray(initial_state_vector, dtype=np.float64).reshape(-1)
    if init.size < 14:
        init = np.pad(init, (0, 14 - init.size))
    euler_deg = np.rad2deg(quat_to_euler(init[6:10]))

    row0 = dict(first)
    row0["time"] = 0.0
    row0["x"] = float(init[0])
    row0["y"] = float(init[1])
    row0["z"] = float(init[2])
    row0["vx"] = float(init[3])
    row0["vy"] = float(init[4])
    row0["vz"] = float(init[5])
    row0["q0"] = float(init[6])
    row0["q1"] = float(init[7])
    row0["q2"] = float(init[8])
    row0["q3"] = float(init[9])
    row0["psi"] = float(euler_deg[0])
    row0["theta"] = float(euler_deg[1])
    row0["gamma"] = float(euler_deg[2])
    row0["wx"] = float(init[10])
    row0["wy"] = float(init[11])
    row0["wz"] = float(init[12])
    row0["mass"] = float(init[13])
    row0["T_actual"] = 0.0
    row0["reward"] = 0.0
    row0["done"] = False
    row0["success"] = False
    row0["failure_reason"] = ""
    row0["k_damp"] = float(k_damp)
    row0["phase"] = str(first.get("phase", "horizontal"))

    rows = list(trajectory_rows)
    if rows and float(rows[0].get("time", 1.0)) <= 1.0e-12:
        return [row0] + rows[1:]
    return [row0] + rows


def _write_single_policy_plots(
    *,
    rows: list[dict[str, Any]],
    initial_state_vector: np.ndarray,
    out_dir: Path,
    k_damp: float,
    trim_mode: str | None,
    handoff_window: dict[str, Any] | None = None,
    state_tail_zoom: bool = False,
) -> dict[str, str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = write_trajectory_csv(rows, out_dir / "trajectory_raw.csv")
    t0_rows = _prepend_t0_row(rows, initial_state_vector, k_damp)
    t0_csv = write_trajectory_csv(t0_rows, out_dir / "trajectory_with_t0.csv")

    paths: dict[str, str] = {
        "trajectory_raw_csv": str(raw_csv),
        "trajectory_with_t0_csv": str(t0_csv),
    }
    if not t0_rows:
        return paths

    fig = plot_trajectory_3d(t0_csv, fig_dir / "trajectory_3d.png", trim_mode=trim_mode)
    _close(fig)
    fig = plot_state(
        t0_csv,
        fig_dir / "state.png",
        trim_mode=trim_mode,
        handoff_window=handoff_window,
        position_tail_zoom=bool(state_tail_zoom),
        euler_theta_ref_deg=-90.0,
    )
    _close(fig)
    fig = plot_action_chain(
        t0_csv,
        fig_dir / "action_chain_real.png",
        combine_gimbal=True,
        real_scale=True,
        trim_mode=trim_mode,
        force_thrust_actual_t0_zero=True,
    )
    _close(fig)
    fig = plot_mass(t0_csv, fig_dir / "mass.png", trim_mode=trim_mode)
    _close(fig)
    paths.update(
        {
            "trajectory_3d": str(fig_dir / "trajectory_3d.png"),
            "state": str(fig_dir / "state.png"),
            "action_chain": str(fig_dir / "action_chain_real.png"),
            "mass": str(fig_dir / "mass.png"),
        }
    )
    return paths


def _single_rollout_horizontal_case(
    env: HorizontalRocketEnv,
    model: Any,
    *,
    seed: int,
    disturbance: WindDisturbanceConfig | None,
    zero_policy: bool,
) -> dict[str, Any]:
    obs, reset_info = env.reset(seed=int(seed))
    max_steps = _max_steps_for_env(env)
    reward_sum = 0.0
    done = False
    info: dict[str, Any] = {}
    zero_action = np.zeros(env.action_space.shape, dtype=np.float64)
    wind_rows: list[dict[str, Any]] = []

    for _ in range(max_steps):
        if disturbance is not None:
            t_global = float(env.time)
            wind = _wind_vec_at_time(t_global, disturbance)
            _apply_wind_for_step(env, wind)
            wind_rows.append(
                {
                    "time_global": float(t_global),
                    "time_local": float(env.time),
                    "wind_x": float(wind[0]),
                    "wind_y": float(wind[1]),
                    "wind_z": float(wind[2]),
                    "wind_speed_mps": float(np.linalg.norm(wind[[0, 2]])),
                    "phase": "horizontal",
                }
            )

        action = zero_action if zero_policy else model.predict(obs, deterministic=True)[0]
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
    rows = list(env.get_trajectory())
    for row in rows:
        row["phase"] = "horizontal"
    return {
        "episode_reward": float(reward_sum),
        "initial_state_vector": np.asarray(init_state, dtype=np.float64),
        "info": info,
        "trajectory_rows": rows,
        "wind_rows": wind_rows,
    }


def _single_rollout_vertical_case(
    env: VerticalRocketEnv,
    model: Any,
    *,
    sample,
    seed: int,
    disturbance: WindDisturbanceConfig | None,
    t_offset: float,
    zero_policy: bool,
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
    max_steps = _max_steps_for_env(env)
    reward_sum = 0.0
    done = False
    info: dict[str, Any] = {"stage": "vertical"}
    zero_action = np.zeros(env.action_space.shape, dtype=np.float64)
    wind_rows: list[dict[str, Any]] = []

    for _ in range(max_steps):
        if disturbance is not None:
            t_global = float(t_offset + env.time)
            wind = _wind_vec_at_time(t_global, disturbance)
            _apply_wind_for_step(env, wind)
            wind_rows.append(
                {
                    "time_global": float(t_global),
                    "time_local": float(env.time),
                    "wind_x": float(wind[0]),
                    "wind_y": float(wind[1]),
                    "wind_z": float(wind[2]),
                    "wind_speed_mps": float(np.linalg.norm(wind[[0, 2]])),
                    "phase": "vertical",
                }
            )

        action = zero_action if zero_policy else model.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum += float(reward)
        done = bool(terminated or truncated)
        if done:
            break

    if not done:
        info = dict(info)
        info["success"] = False
        info["failure_reason"] = "max_steps_exceeded"

    rows = list(env.get_trajectory())
    for row in rows:
        row["phase"] = "vertical"
    return {
        "episode_reward": float(reward_sum),
        "initial_state_vector": env.initial_state_vector.copy(),
        "info": info,
        "trajectory_rows": rows,
        "wind_rows": wind_rows,
    }


def _combine_overall_rows(
    h_rows: list[dict[str, Any]],
    v_rows: list[dict[str, Any]],
    h_env: HorizontalRocketEnv,
) -> tuple[list[dict[str, Any]], float]:
    if not h_rows:
        return [], 0.0
    offset = float(h_rows[-1]["time"]) + float(h_env.env_cfg.dt * h_env.env_cfg.frame_skip)
    if not v_rows:
        return list(h_rows), float(offset)
    shifted: list[dict[str, Any]] = []
    for row in v_rows:
        copied = dict(row)
        copied["time"] = float(copied.get("time", 0.0)) + offset
        copied["phase"] = "vertical"
        shifted.append(copied)
    return list(h_rows) + shifted, float(offset)


def _overall_success_and_reason(h_info: dict[str, Any], v_info: dict[str, Any] | None) -> tuple[bool, str]:
    if not bool(h_info.get("success", False)):
        reason = str(h_info.get("failure_reason") or h_info.get("raw_failure_reason") or "unknown")
        return False, f"horizontal:{reason}"
    if v_info is None:
        return False, "vertical:not_started"
    if bool(v_info.get("success", False)):
        return True, "success"
    reason = str(v_info.get("failure_reason") or v_info.get("raw_failure_reason") or "unknown")
    return False, f"vertical:{reason}"


def _single_overall_rollout(
    *,
    horizontal_model: Any,
    vertical_model: Any,
    seed: int,
    k_damp: float,
    pure_guidance: bool,
    disturbance: WindDisturbanceConfig | None,
) -> dict[str, Any]:
    h_env = HorizontalRocketEnv()
    v_env = VerticalRocketEnv(require_dataset=False)
    _set_env_k_damp(h_env, float(k_damp))
    _set_env_k_damp(v_env, float(k_damp))
    if pure_guidance:
        _set_env_pure_guidance(h_env)
        _set_env_pure_guidance(v_env)

    try:
        h_roll = _single_rollout_horizontal_case(
            h_env,
            horizontal_model,
            seed=int(seed),
            disturbance=disturbance,
            zero_policy=bool(pure_guidance),
        )
        h_rows = list(h_roll["trajectory_rows"])
        h_success = bool(h_roll["info"].get("success", False))
        v_roll: dict[str, Any] | None = None
        v_rows: list[dict[str, Any]] = []
        vertical_start_time: float | None = None
        if h_success and h_rows:
            sample = _row_to_vertical_sample(h_rows[-1])
            vertical_start_time = float(h_rows[-1]["time"]) + float(h_env.env_cfg.dt * h_env.env_cfg.frame_skip)
            v_roll = _single_rollout_vertical_case(
                v_env,
                vertical_model,
                sample=sample,
                seed=int(seed) + 100000,
                disturbance=disturbance,
                t_offset=float(vertical_start_time),
                zero_policy=bool(pure_guidance),
            )
            v_rows = list(v_roll["trajectory_rows"])
        combined_rows, _ = _combine_overall_rows(h_rows, v_rows, h_env)
    finally:
        h_env.close()
        v_env.close()

    if v_roll is None:
        info = dict(h_roll.get("info", {}))
        success = False
        reason = "horizontal:" + str(info.get("failure_reason") or info.get("raw_failure_reason") or "unknown")
        reward = float(h_roll.get("episode_reward", 0.0))
        wind_rows = list(h_roll.get("wind_rows", []))
    else:
        info = dict(v_roll.get("info", {}))
        success, reason = _overall_success_and_reason(h_roll["info"], v_roll["info"])
        reward = float(h_roll.get("episode_reward", 0.0)) + float(v_roll.get("episode_reward", 0.0))
        wind_rows = list(h_roll.get("wind_rows", [])) + list(v_roll.get("wind_rows", []))

    return {
        "episode_reward": float(reward),
        "initial_state_vector": np.asarray(h_roll.get("initial_state_vector", []), dtype=np.float64),
        "info": info,
        "trajectory_rows": combined_rows,
        "wind_rows": wind_rows,
        "horizontal_success": bool(h_success),
        "vertical_attempted": bool(v_roll is not None),
        "vertical_start_time": vertical_start_time,
        "success": bool(success),
        "failure_reason": reason,
    }


def _single_direct_guidance_rollout(
    *,
    seed: int,
    k_damp: float,
) -> dict[str, Any]:
    """Run pure guidance from the initial training distribution to final target."""
    env = OverallRocketEnv()
    _set_env_k_damp(env, float(k_damp))
    _set_env_pure_guidance(env)

    try:
        obs, reset_info = env.reset(seed=int(seed))
        env.active_stage = "vertical"
        env.actuator_state = ActuatorState()
        env.prev_u_actual_for_jerk = np.zeros(3, dtype=np.float64)
        env._apply_initial_tvc_seed()
        obs = env._normalize_obs(env.state)

        max_steps = _max_steps_for_env(env)
        reward_sum = 0.0
        done = False
        info: dict[str, Any] = {"stage": "direct_guidance"}
        zero_action = np.zeros(env.action_space.shape, dtype=np.float64)

        for _ in range(max_steps):
            obs, reward, terminated, truncated, info = env.step(zero_action)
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
        rows = list(env.get_trajectory())
        for row in rows:
            row["phase"] = "direct_guidance"
        success = bool(info.get("success", False))
        reason = "success" if success else str(info.get("failure_reason") or info.get("raw_failure_reason") or "unknown")
        return {
            "episode_reward": float(reward_sum),
            "initial_state_vector": np.asarray(init_state, dtype=np.float64),
            "info": info,
            "trajectory_rows": rows,
            "success": bool(success),
            "failure_reason": reason,
            "vertical_start_time": None,
        }
    finally:
        env.close()


def _write_overall_single_outputs(
    *,
    out_dir: Path,
    policy_rollout: dict[str, Any],
    pure_rollout: dict[str, Any],
    k_damp: float,
) -> dict[str, Any]:
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    policy_rows = list(policy_rollout["trajectory_rows"])
    pure_rows = list(pure_rollout["trajectory_rows"])
    policy_t0_rows = _prepend_t0_row(policy_rows, policy_rollout["initial_state_vector"], float(k_damp))
    pure_t0_rows = _prepend_t0_row(pure_rows, pure_rollout["initial_state_vector"], float(k_damp))

    policy_raw_csv = write_trajectory_csv(policy_rows, out_dir / "overall_policy_trajectory_raw.csv")
    policy_t0_csv = write_trajectory_csv(policy_t0_rows, out_dir / "overall_policy_trajectory_with_t0.csv")
    pure_raw_csv = write_trajectory_csv(pure_rows, out_dir / "overall_pure_guidance_direct_trajectory_raw.csv")
    pure_t0_csv = write_trajectory_csv(pure_t0_rows, out_dir / "overall_pure_guidance_direct_trajectory_with_t0.csv")

    fig_compare_state = fig_dir / "overall_compare_state.png"
    fig_compare_3d = fig_dir / "overall_compare_trajectory_3d.png"
    fig_policy_action = fig_dir / "overall_policy_action_chain_real.png"
    fig_pure_action = fig_dir / "overall_pure_guidance_direct_action_chain_real.png"
    fig_action_compare = fig_dir / "overall_action_chain_compare.png"
    fig_mass_compare = fig_dir / "overall_mass_compare.png"

    fig = plot_state(
        policy_t0_csv,
        save_path=fig_compare_state,
        trim_mode=None,
        base_df_or_path=pure_t0_csv,
        handoff_window=None,
        position_tail_zoom=False,
        euler_theta_ref_deg=-90.0,
        actual_label_suffix="PI-HRL",
        base_label_suffix="guidance",
    )
    _close(fig)
    fig = plot_trajectory_3d_compare(
        policy_t0_csv,
        pure_t0_csv,
        save_path=fig_compare_3d,
        trim_mode=None,
        label="PI-HRL",
        base_label="pure guidance",
    )
    _close(fig)
    fig = plot_action_chain(
        policy_t0_csv,
        save_path=fig_policy_action,
        combine_gimbal=True,
        real_scale=True,
        trim_mode=None,
        force_thrust_actual_t0_zero=True,
    )
    _close(fig)
    fig = plot_action_chain(
        pure_t0_csv,
        save_path=fig_pure_action,
        combine_gimbal=True,
        real_scale=True,
        trim_mode=None,
        force_thrust_actual_t0_zero=True,
    )
    _close(fig)
    fig = plot_action_chain_compare(policy_t0_csv, pure_t0_csv, save_path=fig_action_compare, real_scale=True, trim_mode=None)
    _close(fig)
    fig = plot_mass_compare(policy_t0_csv, pure_t0_csv, save_path=fig_mass_compare, trim_mode=None)
    _close(fig)

    summary = {
        "case": "initial_distribution",
        "comparison": "stagewise_strategy_a_vs_direct_final_target_guidance",
        "policy_success": bool(policy_rollout["success"]),
        "pure_guidance_success": bool(pure_rollout["success"]),
        "policy_failure_reason": str(policy_rollout["failure_reason"]),
        "pure_guidance_failure_reason": str(pure_rollout["failure_reason"]),
        "policy_reward": float(policy_rollout["episode_reward"]),
        "pure_guidance_reward": float(pure_rollout["episode_reward"]),
        "policy_vertical_start_time": policy_rollout.get("vertical_start_time"),
        "pure_guidance_vertical_start_time": None,
        "policy_terminal": _terminal_snapshot(policy_rows),
        "pure_guidance_terminal": _terminal_snapshot(pure_rows),
        "files": {
            "overall_policy_trajectory_raw_csv": str(policy_raw_csv),
            "overall_policy_trajectory_with_t0_csv": str(policy_t0_csv),
            "overall_pure_guidance_direct_trajectory_raw_csv": str(pure_raw_csv),
            "overall_pure_guidance_direct_trajectory_with_t0_csv": str(pure_t0_csv),
            "overall_compare_state_png": str(fig_compare_state),
            "overall_compare_trajectory_3d_png": str(fig_compare_3d),
            "overall_policy_action_png": str(fig_policy_action),
            "overall_pure_guidance_direct_action_png": str(fig_pure_action),
            "overall_action_compare_png": str(fig_action_compare),
            "overall_mass_compare_png": str(fig_mass_compare),
        },
    }
    return summary


def _write_horizontal_compare_outputs(
    *,
    out_dir: Path,
    policy_rollout: dict[str, Any],
    pure_rollout: dict[str, Any],
    k_damp: float,
    disturbance: WindDisturbanceConfig,
) -> dict[str, Any]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    handoff_window = load_yaml("config/tables/table_07_training_eval.yaml")["training_eval"]["horizontal"]["handoff_window"]

    policy_rows = list(policy_rollout["trajectory_rows"])
    pure_rows = list(pure_rollout["trajectory_rows"])
    policy_t0_rows = _prepend_t0_row(policy_rows, policy_rollout["initial_state_vector"], float(k_damp))
    pure_t0_rows = _prepend_t0_row(pure_rows, pure_rollout["initial_state_vector"], float(k_damp))

    policy_raw_csv = write_trajectory_csv(policy_rows, out_dir / "policy_trajectory_raw.csv")
    policy_t0_csv = write_trajectory_csv(policy_t0_rows, out_dir / "policy_trajectory_with_t0.csv")
    pure_raw_csv = write_trajectory_csv(pure_rows, out_dir / "pure_guidance_trajectory_raw.csv")
    pure_t0_csv = write_trajectory_csv(pure_t0_rows, out_dir / "pure_guidance_trajectory_with_t0.csv")
    policy_wind_csv = _write_wind_profile_csv(policy_rollout.get("wind_rows", []), out_dir / "wind_profile_policy.csv")
    pure_wind_csv = _write_wind_profile_csv(
        pure_rollout.get("wind_rows", []),
        out_dir / "wind_profile_pure_guidance.csv",
    )

    fig_policy_3d = fig_dir / "policy_trajectory_3d.png"
    fig_pure_3d = fig_dir / "pure_guidance_trajectory_3d.png"
    fig_compare_3d = fig_dir / "compare_trajectory_3d.png"
    fig_state = fig_dir / "compare_state.png"
    fig_policy_action = fig_dir / "policy_action_chain_real.png"
    fig_pure_action = fig_dir / "pure_guidance_action_chain_real.png"
    fig_action_compare = fig_dir / "action_chain_compare.png"

    fig = plot_trajectory_3d(policy_t0_csv, fig_policy_3d, trim_mode="handoff_first_true")
    _close(fig)
    fig = plot_trajectory_3d(pure_t0_csv, fig_pure_3d, trim_mode="handoff_first_true")
    _close(fig)
    fig = plot_trajectory_3d_compare(policy_t0_csv, pure_t0_csv, fig_compare_3d, trim_mode="handoff_first_true")
    _close(fig)
    fig = plot_state(
        policy_t0_csv,
        fig_state,
        trim_mode="handoff_first_true",
        base_df_or_path=pure_t0_csv,
        handoff_window=handoff_window,
        position_tail_zoom=True,
        euler_theta_ref_deg=-90.0,
    )
    _close(fig)
    fig = plot_action_chain(
        policy_t0_csv,
        fig_policy_action,
        combine_gimbal=True,
        real_scale=True,
        trim_mode="handoff_first_true",
        force_thrust_actual_t0_zero=True,
    )
    _close(fig)
    fig = plot_action_chain(
        pure_t0_csv,
        fig_pure_action,
        combine_gimbal=True,
        real_scale=True,
        trim_mode="handoff_first_true",
        force_thrust_actual_t0_zero=True,
    )
    _close(fig)
    fig = plot_action_chain_compare(
        policy_t0_csv,
        pure_t0_csv,
        fig_action_compare,
        real_scale=True,
        trim_mode="handoff_first_true",
    )
    _close(fig)

    summary = {
        "disturbance": asdict(disturbance),
        "policy_success": bool(policy_rollout["info"].get("success", False)),
        "pure_guidance_success": bool(pure_rollout["info"].get("success", False)),
        "policy_failure_reason": str(policy_rollout["info"].get("failure_reason") or policy_rollout["info"].get("raw_failure_reason") or ""),
        "pure_guidance_failure_reason": str(pure_rollout["info"].get("failure_reason") or pure_rollout["info"].get("raw_failure_reason") or ""),
        "policy_reward": float(policy_rollout["episode_reward"]),
        "pure_guidance_reward": float(pure_rollout["episode_reward"]),
        "policy_terminal": _terminal_snapshot(policy_rows),
        "pure_guidance_terminal": _terminal_snapshot(pure_rows),
        "files": {
            "policy_trajectory_raw_csv": str(policy_raw_csv),
            "policy_trajectory_with_t0_csv": str(policy_t0_csv),
            "pure_guidance_trajectory_raw_csv": str(pure_raw_csv),
            "pure_guidance_trajectory_with_t0_csv": str(pure_t0_csv),
            "wind_profile_policy_csv": str(policy_wind_csv),
            "wind_profile_pure_guidance_csv": str(pure_wind_csv),
            "policy_trajectory_3d_png": str(fig_policy_3d),
            "pure_guidance_trajectory_3d_png": str(fig_pure_3d),
            "compare_trajectory_3d_png": str(fig_compare_3d),
            "compare_state_png": str(fig_state),
            "policy_action_png": str(fig_policy_action),
            "pure_guidance_action_png": str(fig_pure_action),
            "action_compare_png": str(fig_action_compare),
        },
    }
    return summary


def evaluate_single_horizontal(
    *,
    model_path: Path,
    env_config_path: Path,
    eval_tag: str,
    seed: int,
    k_damp: float | None,
    wind_config: WindDisturbanceConfig,
) -> dict[str, Any]:
    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(env_config_path)
    out_dir = PROJECT_ROOT / "store/eval/horizontal" / str(eval_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_policy = HorizontalRocketEnv()
    env_pure = HorizontalRocketEnv()
    if k_damp is not None:
        _set_horizontal_k_damp(env_policy, float(k_damp))
        _set_horizontal_k_damp(env_pure, float(k_damp))
    _set_env_pure_guidance(env_pure)
    model = SAC.load(str(model_path), env=env_policy)

    try:
        policy_rollout = _single_rollout_horizontal_case(
            env_policy,
            model,
            seed=int(seed),
            disturbance=wind_config,
            zero_policy=False,
        )
        pure_rollout = _single_rollout_horizontal_case(
            env_pure,
            _ZeroPolicy(action_dim=3),
            seed=int(seed),
            disturbance=wind_config,
            zero_policy=True,
        )
        case_summary = _write_horizontal_compare_outputs(
            out_dir=out_dir,
            policy_rollout=policy_rollout,
            pure_rollout=pure_rollout,
            k_damp=float(env_policy.env_cfg.k_damp),
            disturbance=wind_config,
        )
        summary = {
            "mode": "horizontal_single_trajectory_crosswind_compare",
            "seed": int(seed),
            "k_damp": float(env_policy.env_cfg.k_damp),
            "model_path": str(model_path),
            "env_config_path": str(env_config_path),
            "output_dir": str(out_dir),
            "case": case_summary,
            "plot_paths": case_summary["files"],
        }
    finally:
        env_policy.close()
        env_pure.close()

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def evaluate_single_vertical(
    *,
    model_path: Path,
    env_config_path: Path,
    eval_tag: str,
    seed: int,
    k_damp: float | None,
    require_dataset: bool,
) -> dict[str, Any]:
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(env_config_path)
    dataset_override = _ensure_vertical_dataset_override()
    out_dir = PROJECT_ROOT / "store/eval/vertical" / str(eval_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = VerticalRocketEnv(require_dataset=bool(require_dataset))
    if k_damp is not None:
        _set_vertical_k_damp(env, float(k_damp))
    model = PPO.load(str(model_path))

    try:
        rollout = _single_vertical_rollout(env, model, seed=int(seed))
        rows = list(rollout["trajectory_rows"])
        for row in rows:
            row["phase"] = "vertical"
        plot_paths = _write_single_policy_plots(
            rows=rows,
            initial_state_vector=rollout["initial_state_vector"],
            out_dir=out_dir,
            k_damp=float(env.env_cfg.k_damp),
            trim_mode=None,
            state_tail_zoom=False,
        )
        summary = {
            "mode": "vertical_single_trajectory",
            "seed": int(seed),
            "k_damp": float(env.env_cfg.k_damp),
            "model_path": str(model_path),
            "env_config_path": str(env_config_path),
            "require_dataset": bool(require_dataset),
            "stage0_samples_path": os.environ.get("PIHRL_STAGE0_INITIAL_SAMPLES_PATH", ""),
            "default_dataset_override_applied": dataset_override,
            "output_dir": str(out_dir),
            "plot_paths": plot_paths,
        }
        summary.update(_rollout_summary(rollout))
    finally:
        env.close()

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def evaluate_single_overall(
    *,
    strategy_json_path: Path,
    eval_tag: str,
    seed: int,
    k_damp: float,
) -> dict[str, Any]:
    strategy = _load_strategy_config(strategy_json_path)
    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(strategy["horizontal_env_config_path"])
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(strategy["vertical_env_config_path"])

    out_dir = PROJECT_ROOT / "store/eval/overall" / str(eval_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    h_model = SAC.load(str(strategy["horizontal_model_path"]))
    v_model = PPO.load(str(strategy["vertical_model_path"]))

    policy_rollout = _single_overall_rollout(
        horizontal_model=h_model,
        vertical_model=v_model,
        seed=int(seed),
        k_damp=float(k_damp),
        pure_guidance=False,
        disturbance=None,
    )
    pure_rollout = _single_direct_guidance_rollout(
        seed=int(seed),
        k_damp=float(k_damp),
    )

    case_summary = _write_overall_single_outputs(
        out_dir=out_dir,
        policy_rollout=policy_rollout,
        pure_rollout=pure_rollout,
        k_damp=float(k_damp),
    )

    summary = {
        "mode": "overall_single_trajectory_initial_distribution",
        "seed": int(seed),
        "k_damp": float(k_damp),
        "strategy_json_path": str(strategy_json_path),
        "horizontal_model_path": str(strategy["horizontal_model_path"]),
        "vertical_model_path": str(strategy["vertical_model_path"]),
        "horizontal_env_config_path": str(strategy["horizontal_env_config_path"]),
        "vertical_env_config_path": str(strategy["vertical_env_config_path"]),
        "output_dir": str(out_dir),
        "case": case_summary,
        "plot_paths": case_summary["files"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one deterministic trajectory and generate reference plots.")
    parser.add_argument("--mode", choices=["horizontal", "vertical", "overall", "all"], default="overall")
    parser.add_argument("--eval-tag", type=str, default="single_trajectory")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--k-damp", type=float, default=None)
    parser.add_argument("--strategy-json-path", type=Path, default=DEFAULT_STRATEGY_JSON)
    parser.add_argument("--horizontal-model-path", type=Path, default=DEFAULT_HORIZONTAL_MODEL)
    parser.add_argument("--vertical-model-path", type=Path, default=DEFAULT_VERTICAL_MODEL)
    parser.add_argument("--horizontal-env-config-path", type=Path, default=DEFAULT_HORIZONTAL_CONFIG)
    parser.add_argument("--vertical-env-config-path", type=Path, default=DEFAULT_VERTICAL_CONFIG)
    parser.add_argument("--no-require-dataset", action="store_true")
    parser.add_argument("--wind-base-speed", type=float, default=8.0)
    parser.add_argument("--wind-gust-speed", type=float, default=10.0)
    parser.add_argument("--wind-direction-deg", type=float, default=45.0)
    parser.add_argument("--wind-start-s", type=float, default=8.0)
    parser.add_argument("--wind-end-s", type=float, default=34.0)
    parser.add_argument("--wind-period-s", type=float, default=5.0)
    args = parser.parse_args()

    wind_config = WindDisturbanceConfig(
        base_speed_mps=float(args.wind_base_speed),
        gust_speed_mps=float(args.wind_gust_speed),
        direction_deg=float(args.wind_direction_deg),
        start_s=float(args.wind_start_s),
        end_s=float(args.wind_end_s),
        period_s=float(args.wind_period_s),
    )

    results: dict[str, Any] = {}
    if args.mode in ("horizontal", "all"):
        h_seed = int(args.seed if args.seed is not None else 1673000)
        h_tag = str(args.eval_tag) if args.mode == "horizontal" else f"{args.eval_tag}_horizontal"
        results["horizontal"] = evaluate_single_horizontal(
            model_path=args.horizontal_model_path,
            env_config_path=args.horizontal_env_config_path,
            eval_tag=h_tag,
            seed=h_seed,
            k_damp=args.k_damp,
            wind_config=wind_config,
        )

    if args.mode in ("vertical", "all"):
        v_seed = int(args.seed if args.seed is not None else 659800)
        v_tag = str(args.eval_tag) if args.mode == "vertical" else f"{args.eval_tag}_vertical"
        results["vertical"] = evaluate_single_vertical(
            model_path=args.vertical_model_path,
            env_config_path=args.vertical_env_config_path,
            eval_tag=v_tag,
            seed=v_seed,
            k_damp=args.k_damp,
            require_dataset=(not bool(args.no_require_dataset)),
        )

    if args.mode in ("overall", "all"):
        o_seed = int(args.seed if args.seed is not None else 1673000)
        o_tag = str(args.eval_tag) if args.mode == "overall" else f"{args.eval_tag}_overall"
        results["overall"] = evaluate_single_overall(
            strategy_json_path=args.strategy_json_path,
            eval_tag=o_tag,
            seed=o_seed,
            k_damp=float(args.k_damp if args.k_damp is not None else 1.0),
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
