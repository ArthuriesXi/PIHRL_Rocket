"""Stage1 horizontal SAC training pipeline with damping anneal."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from agent.algorithms.sac_builder import build_sac
from agent.checkpoint.best_model import copy_best_model
from env.core.constants import PROJECT_ROOT, load_yaml
from env.dynamics.quaternion import quat_to_dcm_body_to_inertial, quat_to_euler
from env.gym_envs.horizontal_env import HorizontalRocketEnv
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


STATE_LABELS = ("x", "y", "z", "vx", "vy", "vz", "q0", "q1", "q2", "q3", "wx", "wy", "wz", "m")


def _fmt_state(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size < len(STATE_LABELS):
        arr = np.pad(arr, (0, len(STATE_LABELS) - arr.size))
    return " ".join(f"{name} {arr[idx]:.6f}" for idx, name in enumerate(STATE_LABELS))


def _attitude_summary_from_state(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size < 10:
        return "psi_deg 0.000000 theta_deg 0.000000 gamma_deg 0.000000 tilt_deg 0.000000"
    q = arr[6:10]
    euler_deg = np.rad2deg(quat_to_euler(q))
    r_bi = quat_to_dcm_body_to_inertial(q)
    body_x_inertial = r_bi @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    cos_tilt = float(np.clip(np.dot(body_x_inertial, np.array([0.0, 1.0, 0.0], dtype=np.float64)), -1.0, 1.0))
    tilt_deg = float(np.rad2deg(np.arccos(cos_tilt)))
    return (
        f"psi_deg {float(euler_deg[0]):.6f} "
        f"theta_deg {float(euler_deg[1]):.6f} "
        f"gamma_deg {float(euler_deg[2]):.6f} "
        f"tilt_deg {tilt_deg:.6f}"
    )


def _fmt_state_console(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size < 14:
        arr = np.pad(arr, (0, 14 - arr.size))
    return (
        f"x {arr[0]:.6f} y {arr[1]:.6f} z {arr[2]:.6f} "
        f"vx {arr[3]:.6f} vy {arr[4]:.6f} vz {arr[5]:.6f} "
        f"wx {arr[10]:.6f} wy {arr[11]:.6f} wz {arr[12]:.6f} "
        f"m {arr[13]:.6f} "
        f"{_attitude_summary_from_state(arr)}"
    )


def _set_env_k_damp(env: HorizontalRocketEnv, k_damp: float) -> None:
    env.env_cfg.k_damp = float(k_damp)
    env.env_raw_cfg.setdefault("control", {})
    env.env_raw_cfg["control"]["k_damp"] = float(k_damp)


def _load_training_eval_table() -> dict[str, Any]:
    return load_yaml("config/tables/table_07_training_eval.yaml")["training_eval"]


def _load_damping_schedule() -> list[float]:
    values = load_yaml("config/tables/table_02_attitude_stabilization.yaml")["attitude_stabilization"]["damping_schedule"]["value"]
    return [float(v) for v in values]


def _max_steps_for_env(env: HorizontalRocketEnv) -> int:
    denom = float(env.env_cfg.dt * env.env_cfg.frame_skip)
    if denom <= 0.0:
        return 1000
    return int(np.ceil(env.env_cfg.max_time / denom)) + 5


def _terminal_state_and_euler(info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    use_best = str(info.get("success_mode", "")) == "best_point" and info.get("best_state_vector") is not None
    if use_best:
        state_vec = np.asarray(info["best_state_vector"], dtype=np.float64)
        euler_deg = np.asarray(info.get("best_euler_deg", info.get("euler_deg", [0.0, -90.0, 0.0])), dtype=np.float64)
    else:
        state_vec = np.asarray(info.get("state_vector", np.zeros(14, dtype=np.float64)), dtype=np.float64)
        euler_deg = np.asarray(info.get("euler_deg", [0.0, -90.0, 0.0]), dtype=np.float64)
    return state_vec, euler_deg


def _trajectory_tvc_switch_count(
    trajectory_rows: list[dict[str, Any]],
    deadzone_deg: float = 0.05,
    min_dwell_steps: int = 2,
) -> float:
    if not trajectory_rows:
        return 999.0
    yaw = np.asarray([float(r.get("delta_yaw_actual", 0.0)) for r in trajectory_rows], dtype=np.float64)
    pitch = np.asarray([float(r.get("delta_pitch_actual", 0.0)) for r in trajectory_rows], dtype=np.float64)
    if yaw.size < 2 or pitch.size < 2:
        return 999.0
    dz = float(np.deg2rad(max(0.0, deadzone_deg)))
    min_dwell = int(max(1, min_dwell_steps))

    def _count(arr: np.ndarray) -> int:
        c = 0
        latched_sign = 0
        dwell = 0
        for a in arr:
            if a > dz:
                s = 1
            elif a < -dz:
                s = -1
            else:
                s = 0

            if s == 0:
                dwell += 1
                continue
            if latched_sign == 0:
                latched_sign = s
                dwell = 1
                continue
            if s == latched_sign:
                dwell += 1
                continue
            if dwell >= min_dwell:
                c += 1
            latched_sign = s
            dwell = 1
        return c

    return float(_count(yaw) + _count(pitch))


def _trajectory_tvc_stats(
    trajectory_rows: list[dict[str, Any]],
    switch_deadzone_deg: float = 0.05,
    switch_min_dwell_steps: int = 2,
) -> dict[str, float]:
    if not trajectory_rows:
        return {
            "tvc_switch_count": 999.0,
            "tvc_jitter": 999.0,
            "tvc_rate": 999.0,
        }
    yaw = np.asarray([float(r.get("delta_yaw_actual", 0.0)) for r in trajectory_rows], dtype=np.float64)
    pitch = np.asarray([float(r.get("delta_pitch_actual", 0.0)) for r in trajectory_rows], dtype=np.float64)
    t = np.asarray([float(r.get("time", 0.0)) for r in trajectory_rows], dtype=np.float64)
    if yaw.size < 3 or pitch.size < 3:
        return {
            "tvc_switch_count": 999.0,
            "tvc_jitter": 999.0,
            "tvc_rate": 999.0,
        }
    dt_arr = np.diff(t)
    dt = float(np.median(dt_arr)) if dt_arr.size > 0 else 0.1
    dt = max(dt, 1.0e-6)
    dy = np.diff(yaw)
    dp = np.diff(pitch)
    rate_y = dy / dt
    rate_p = dp / dt
    if rate_y.size >= 2 and rate_p.size >= 2:
        jerk_y = np.diff(rate_y) / dt
        jerk_p = np.diff(rate_p) / dt
        mean_abs_jerk_deg_s2 = float(np.rad2deg(np.mean(np.abs(jerk_y)) + np.mean(np.abs(jerk_p))))
    else:
        mean_abs_jerk_deg_s2 = 999.0
    mean_abs_step_deg = float(np.rad2deg(np.mean(np.abs(dy)) + np.mean(np.abs(dp))))
    mean_abs_rate_deg_s = float(np.rad2deg(np.mean(np.abs(rate_y)) + np.mean(np.abs(rate_p))))
    max_abs_step_deg = float(np.rad2deg(max(np.max(np.abs(dy)), np.max(np.abs(dp)))))
    composite_jitter = float(mean_abs_step_deg + 0.02 * mean_abs_jerk_deg_s2 + 0.2 * max_abs_step_deg)
    return {
        "tvc_switch_count": _trajectory_tvc_switch_count(
            trajectory_rows,
            deadzone_deg=float(switch_deadzone_deg),
            min_dwell_steps=int(switch_min_dwell_steps),
        ),
        "tvc_jitter": composite_jitter,
        "tvc_rate": mean_abs_rate_deg_s,
    }


def _trajectory_handoff_window_success(
    trajectory_rows: list[dict[str, Any]],
    success_window: dict[str, Any],
    handoff_cfg: dict[str, Any],
) -> bool:
    if not trajectory_rows:
        return False
    required_hold_steps = int(max(1, handoff_cfg.get("required_hold_steps", 1)))
    terminal_window_steps = int(max(required_hold_steps, handoff_cfg.get("terminal_window_steps", required_hold_steps)))
    enable_tvc_constraints = bool(handoff_cfg.get("enable_tvc_constraints", False))
    max_omega_deg_s = float(max(0.0, handoff_cfg.get("max_omega_deg_s", 1.0e9)))
    max_tvc_rate_deg_s = float(max(0.0, handoff_cfg.get("max_tvc_rate_deg_s", 1.0e9)))
    max_tvc_jitter_deg_s2 = float(max(0.0, handoff_cfg.get("max_tvc_jitter_deg_s2", 1.0e12)))

    n = len(trajectory_rows)
    yaw = np.asarray([float(r.get("delta_yaw_actual", 0.0)) for r in trajectory_rows], dtype=np.float64)
    pitch = np.asarray([float(r.get("delta_pitch_actual", 0.0)) for r in trajectory_rows], dtype=np.float64)
    t = np.asarray([float(r.get("time", 0.0)) for r in trajectory_rows], dtype=np.float64)
    dt_arr = np.diff(t)
    dt = float(np.median(dt_arr)) if dt_arr.size > 0 else 0.1
    dt = max(dt, 1.0e-6)

    rate = np.zeros(n, dtype=np.float64)
    jitter = np.zeros(n, dtype=np.float64)
    if n >= 2:
        dy = np.diff(yaw)
        dp = np.diff(pitch)
        rate_step = np.rad2deg(np.maximum(np.abs(dy), np.abs(dp)) / dt)
        rate[1:] = rate_step
    if n >= 3:
        jerk_step = np.abs(np.diff(rate)) / dt
        jitter[2:] = jerk_step[1:]

    start = max(0, n - terminal_window_steps)
    hold = 0
    for idx in range(start, n):
        row = trajectory_rows[idx]
        theta = float(row.get("theta", 0.0))
        gamma = float(row.get("gamma", 0.0))
        in_window = all(
            [
                float(success_window["x"][0]) <= float(row.get("x", 0.0)) <= float(success_window["x"][1]),
                float(success_window["z"][0]) <= float(row.get("z", 0.0)) <= float(success_window["z"][1]),
                float(success_window["vx"][0]) <= float(row.get("vx", 0.0)) <= float(success_window["vx"][1]),
                float(success_window["vz"][0]) <= float(row.get("vz", 0.0)) <= float(success_window["vz"][1]),
                float(success_window["y"][0]) <= float(row.get("y", 0.0)) <= float(success_window["y"][1]),
                float(success_window["vy"][0]) <= float(row.get("vy", 0.0)) <= float(success_window["vy"][1]),
                float(success_window["theta_deg"][0]) <= theta <= float(success_window["theta_deg"][1]),
                abs(gamma) <= float(success_window["gamma_abs_deg_max"]),
            ]
        )
        omega_norm_deg_s = float(np.rad2deg(np.linalg.norm([float(row.get("wx", 0.0)), float(row.get("wy", 0.0)), float(row.get("wz", 0.0))])))
        ok = in_window and omega_norm_deg_s <= max_omega_deg_s
        if ok and enable_tvc_constraints:
            ok = bool(rate[idx] <= max_tvc_rate_deg_s and jitter[idx] <= max_tvc_jitter_deg_s2)

        if ok:
            hold += 1
            if hold >= required_hold_steps:
                return True
        else:
            hold = 0
    return False


def _selection_cfg() -> dict[str, float | bool]:
    evaluation_cfg = _load_training_eval_table().get("evaluation", {})
    selection_cfg = evaluation_cfg.get("selection", {})
    return {
        "use_composite_score": bool(selection_cfg.get("use_composite_score", True)),
        "tvc_switch_weight": float(selection_cfg.get("tvc_switch_weight", 0.0)),
        "tvc_jitter_weight": float(selection_cfg.get("tvc_jitter_weight", 0.0)),
        "tvc_rate_weight": float(selection_cfg.get("tvc_rate_weight", 0.0)),
        "handoff_stability_bonus_weight": float(selection_cfg.get("handoff_stability_bonus_weight", 0.0)),
    }


def _composite_eval_score(eval_summary: dict[str, Any], selection_cfg: dict[str, float | bool]) -> float:
    sr = float(eval_summary.get("success_rate", 0.0))
    sw = float(selection_cfg.get("tvc_switch_weight", 0.0))
    jw = float(selection_cfg.get("tvc_jitter_weight", 0.0))
    rw = float(selection_cfg.get("tvc_rate_weight", 0.0))
    bw = float(selection_cfg.get("handoff_stability_bonus_weight", 0.0))
    switch_count = float(eval_summary.get("tvc_switch_count", 0.0))
    jitter = float(eval_summary.get("tvc_jitter", 0.0))
    tvc_rate = float(eval_summary.get("tvc_rate", 0.0))
    handoff_sr = float(eval_summary.get("handoff_window_success_rate", 0.0))
    return float(sr - sw * switch_count - jw * jitter - rw * tvc_rate + bw * handoff_sr)


def _single_rollout(env: HorizontalRocketEnv, model: SAC, seed: int) -> dict[str, Any]:
    obs, reset_info = env.reset(seed=seed)
    max_steps = _max_steps_for_env(env)
    episode_reward = 0.0
    done = False
    info: dict[str, Any] = {}

    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += float(reward)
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
        "episode_reward": float(episode_reward),
        "initial_state_vector": np.asarray(init_state, dtype=np.float64),
        "info": info,
        "trajectory_rows": env.get_trajectory(),
    }


def _annealed_ratio(progress: float, initial_ratio: float, final_ratio: float) -> float:
    p = float(np.clip(progress, 0.0, 1.0))
    return float(initial_ratio + (final_ratio - initial_ratio) * p)


def _build_expert_replay_env(base_k_damp: float) -> HorizontalRocketEnv:
    """Expert env where guidance is dominant and policy action is used as total-output label."""
    env = HorizontalRocketEnv()
    _set_env_k_damp(env, float(base_k_damp))
    env.env_cfg.guidance_blend_initial = 1.0
    env.env_cfg.guidance_blend_final = 1.0
    env.env_cfg.residual_gain_initial = 0.0
    env.env_cfg.residual_gain_final = 0.0
    env.env_cfg.policy_total_mix_initial = 1.0
    env.env_cfg.policy_total_mix_final = 1.0
    env.env_cfg.blend_anneal_episodes = 1
    env.env_cfg.policy_output_total_mix = 1.0
    return env


def _inject_expert_replay(
    model: SAC,
    expert_env: HorizontalRocketEnv,
    insert_steps: int,
    seed: int,
    policy_blend: float = 0.0,
    action_noise_std: float = 0.0,
) -> int:
    if int(insert_steps) <= 0 or getattr(model, "replay_buffer", None) is None:
        return 0
    rng = np.random.default_rng(int(seed) + 2027)
    blend = float(np.clip(policy_blend, 0.0, 1.0))
    noise_std = max(float(action_noise_std), 0.0)

    action_template = np.zeros(expert_env.action_space.shape, dtype=np.float32)
    action_low = np.asarray(expert_env.action_space.low, dtype=np.float32)
    action_high = np.asarray(expert_env.action_space.high, dtype=np.float32)
    obs, _ = expert_env.reset(seed=int(seed))
    inserted = 0

    while inserted < int(insert_steps):
        next_obs, reward, terminated, truncated, info = expert_env.step(action_template)
        done_flag = bool(terminated or truncated)
        expert_action = np.asarray(info.get("u_cmd", action_template), dtype=np.float32).reshape(-1)
        if expert_action.shape != action_template.shape or np.any(~np.isfinite(expert_action)):
            expert_action = action_template.copy()
        if blend > 1.0e-6:
            try:
                policy_action, _ = model.predict(obs, deterministic=False)
                policy_action = np.asarray(policy_action, dtype=np.float32).reshape(-1)
                if policy_action.shape == action_template.shape and np.all(np.isfinite(policy_action)):
                    expert_action = (1.0 - blend) * expert_action + blend * policy_action
            except Exception:
                pass
        if noise_std > 1.0e-8:
            expert_action = expert_action + rng.normal(0.0, noise_std, size=expert_action.shape).astype(np.float32)
        expert_action = np.clip(expert_action, action_low, action_high)

        model.replay_buffer.add(
            obs=np.asarray([obs], dtype=np.float32),
            next_obs=np.asarray([next_obs], dtype=np.float32),
            action=np.asarray([expert_action], dtype=np.float32),
            reward=np.asarray([float(reward)], dtype=np.float32),
            done=np.asarray([float(done_flag)], dtype=np.float32),
            infos=[dict(info)],
        )
        inserted += 1
        if done_flag:
            obs, _ = expert_env.reset(seed=int(seed) + int(inserted) * 31 + 7)
        else:
            obs = next_obs
    return int(inserted)


class EpisodePrintCallback(BaseCallback):
    """Per-episode terminal printer and reward recorder."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.n_envs = 1
        self.episode_id = 0
        self.current_rewards: list[float] = [0.0]
        self.current_initial_states: list[np.ndarray | None] = [None]
        self.records: list[dict[str, Any]] = []

    def _on_training_start(self) -> None:
        self.n_envs = int(self.training_env.num_envs)
        self.current_rewards = [0.0 for _ in range(self.n_envs)]
        self.current_initial_states = [None for _ in range(self.n_envs)]

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards"))
        dones = np.asarray(self.locals.get("dones"))
        infos = self.locals.get("infos")

        if rewards.size == 0 or dones.size == 0 or infos is None:
            return True

        for idx in range(self.n_envs):
            reward = float(rewards[idx])
            done = bool(dones[idx])
            info = infos[idx]
            self.current_rewards[idx] += reward

            if self.current_initial_states[idx] is None:
                init_state = info.get("initial_state_vector")
                if init_state is not None:
                    self.current_initial_states[idx] = np.asarray(init_state, dtype=np.float64).copy()

            if not done:
                continue

            self.episode_id += 1
            terminal_state, _ = _terminal_state_and_euler(info)
            success = bool(info.get("success", False))
            if success:
                reason = "success"
            else:
                reason = info.get("failure_reason") or info.get("raw_failure_reason") or "unknown"
            initial_state = self.current_initial_states[idx]
            if initial_state is None:
                initial_state = np.zeros(14, dtype=np.float64)

            print(f"episode {self.episode_id} reward {self.current_rewards[idx]:.6f}")
            print(f"initial_state {_fmt_state_console(initial_state)}")
            print(f"terminal_state {_fmt_state_console(terminal_state)}")
            print(f"result {'success' if success else 'failure'} reason {reason}")

            self.records.append(
                {
                    "episode": int(self.episode_id),
                    "reward": float(self.current_rewards[idx]),
                    "success": bool(success),
                    "failure_reason": str(reason),
                }
            )

            self.current_rewards[idx] = 0.0
            self.current_initial_states[idx] = None

        return True


@dataclass
class TrainRoundResult:
    round_index: int
    attempt_index: int
    k_damp: float
    model_path: str
    config_path: str
    save_dir: str
    mean_episode_reward: float
    episodes_finished: int
    total_timesteps: int
    wall_time_sec: float


def train_horizontal_round(
    round_index: int,
    k_damp: float,
    total_timesteps: int,
    seed: int,
    attempt_index: int = 0,
    init_model_path: str | None = None,
) -> TrainRoundResult:
    train_cfg = load_yaml("config/train/sac_horizontal.yaml")
    save_dir = PROJECT_ROOT / f"store/train/horizontal/horizontal{round_index}train"
    checkpoint_dir = save_dir / "checkpoints"
    figures_dir = save_dir / "figures"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    env = HorizontalRocketEnv()
    _set_env_k_damp(env, k_damp)

    run_cfg = dict(train_cfg)
    run_cfg.setdefault("run", {})
    run_cfg["run"]["total_timesteps"] = int(total_timesteps)
    run_cfg["seed"] = int(seed)
    run_cfg["k_damp"] = float(k_damp)
    run_cfg["round_index"] = int(round_index)
    run_cfg["attempt_index"] = int(attempt_index)
    run_cfg["init_model_path"] = init_model_path or ""
    config_path = save_dir / "config.json"
    config_path.write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    if init_model_path:
        model = SAC.load(init_model_path, env=env, seed=int(seed))
    else:
        model = build_sac(env, "config/train/sac_horizontal.yaml")
        model.seed = int(seed)

    expert_cfg = dict(train_cfg.get("expert_replay", {}))
    expert_enabled = bool(expert_cfg.get("enabled", False))
    expert_inserted_total = 0
    callback = EpisodePrintCallback()
    start_t = time.time()
    if expert_enabled:
        expert_env = _build_expert_replay_env(float(k_damp))
        try:
            prefill_steps = int(max(0, expert_cfg.get("prefill_steps", 0)))
            policy_blend_initial = float(np.clip(expert_cfg.get("policy_blend_initial", 0.0), 0.0, 1.0))
            policy_blend_final = float(np.clip(expert_cfg.get("policy_blend_final", 0.1), 0.0, 1.0))
            action_noise_std = float(max(0.0, expert_cfg.get("action_noise_std", 0.02)))
            if prefill_steps > 0:
                expert_inserted_total += _inject_expert_replay(
                    model=model,
                    expert_env=expert_env,
                    insert_steps=prefill_steps,
                    seed=int(seed) + 900000,
                    policy_blend=policy_blend_initial,
                    action_noise_std=action_noise_std,
                )

            chunk_steps = int(max(1, expert_cfg.get("chunk_steps", total_timesteps)))
            ratio_initial = float(np.clip(expert_cfg.get("initial_ratio", 0.5), 0.0, 1.0))
            ratio_final = float(np.clip(expert_cfg.get("final_ratio", 0.1), 0.0, 1.0))
            min_insert_steps = int(max(0, expert_cfg.get("min_insert_steps", 0)))
            max_insert_steps = int(max(min_insert_steps, expert_cfg.get("max_insert_steps", 5000)))
            trained = 0
            while trained < int(total_timesteps):
                chunk = int(min(chunk_steps, int(total_timesteps) - trained))
                progress = float(trained / max(int(total_timesteps), 1))
                ratio = _annealed_ratio(progress, ratio_initial, ratio_final)
                policy_blend = _annealed_ratio(progress, policy_blend_initial, policy_blend_final)
                insert_steps = int(np.clip(round(chunk * ratio), min_insert_steps, max_insert_steps))
                expert_inserted_total += _inject_expert_replay(
                    model=model,
                    expert_env=expert_env,
                    insert_steps=insert_steps,
                    seed=int(seed) + 910000 + trained,
                    policy_blend=policy_blend,
                    action_noise_std=action_noise_std,
                )
                model.learn(
                    total_timesteps=chunk,
                    callback=callback,
                    log_interval=1000,
                    reset_num_timesteps=bool((not init_model_path) and trained == 0),
                )
                trained += chunk
        finally:
            expert_env.close()
    else:
        model.learn(
            total_timesteps=int(total_timesteps),
            callback=callback,
            log_interval=1000,
            reset_num_timesteps=not bool(init_model_path),
        )
    elapsed = float(time.time() - start_t)

    model_name = f"horizontal_round{round_index}_attempt{attempt_index}_model.zip"
    model_path = checkpoint_dir / model_name
    model.save(str(model_path))

    traj_rows = _single_rollout(env, model, seed=int(seed + 10000))["trajectory_rows"]
    write_trajectory_csv(traj_rows, save_dir / "trajectory.csv")

    episode_rewards_path = save_dir / "episode_rewards.csv"
    ep_df_new = pd.DataFrame(callback.records)
    if episode_rewards_path.exists():
        ep_df_old = pd.read_csv(episode_rewards_path)
        ep_df = pd.concat([ep_df_old, ep_df_new], ignore_index=True)
    else:
        ep_df = ep_df_new
    ep_df.to_csv(episode_rewards_path, index=False)

    mean_reward = float(ep_df_new["reward"].mean()) if not ep_df_new.empty else 0.0
    metrics_row = {
        "round_index": int(round_index),
        "attempt_index": int(attempt_index),
        "k_damp": float(k_damp),
        "total_timesteps": int(total_timesteps),
        "episodes_finished": int(len(callback.records)),
        "mean_episode_reward": float(mean_reward),
        "model_path": str(model_path),
        "wall_time_sec": float(elapsed),
        "expert_replay_enabled": bool(expert_enabled),
        "expert_replay_inserted_steps": int(expert_inserted_total),
    }

    metrics_path = save_dir / "metrics.csv"
    metrics_df_new = pd.DataFrame([metrics_row])
    if metrics_path.exists():
        metrics_df_old = pd.read_csv(metrics_path)
        metrics_df = pd.concat([metrics_df_old, metrics_df_new], ignore_index=True)
    else:
        metrics_df = metrics_df_new
    metrics_df.to_csv(metrics_path, index=False)

    readme_path = save_dir / "README.md"
    readme_path.write_text(
        "\n".join(
            [
                "# Horizontal Stage Training",
                "",
                f"- round_index: {round_index}",
                f"- attempt_index: {attempt_index}",
                f"- algorithm: SAC",
                f"- k_damp: {k_damp}",
                f"- total_timesteps: {total_timesteps}",
                f"- seed: {seed}",
                "- terminal print: four lines per episode (episode reward / initial state / terminal state / result reason)",
            ]
        ),
        encoding="utf-8",
    )

    return TrainRoundResult(
        round_index=int(round_index),
        attempt_index=int(attempt_index),
        k_damp=float(k_damp),
        model_path=str(model_path),
        config_path=str(config_path),
        save_dir=str(save_dir),
        mean_episode_reward=float(mean_reward),
        episodes_finished=int(len(callback.records)),
        total_timesteps=int(total_timesteps),
        wall_time_sec=float(elapsed),
    )


def evaluate_horizontal_model(
    model_path: str,
    round_index: int,
    k_damp: float,
    episodes: int,
    seed: int,
    eval_tag: str | None = None,
) -> dict[str, Any]:
    eval_dir_name = eval_tag if eval_tag else f"horizontal{round_index}test"
    eval_dir = PROJECT_ROOT / f"store/eval/horizontal/{eval_dir_name}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    env = HorizontalRocketEnv()
    _set_env_k_damp(env, k_damp)
    model = SAC.load(model_path, env=env)

    table_eval = _load_training_eval_table()
    target_pos = np.asarray(table_eval["horizontal"]["guidance_target"]["position"], dtype=np.float64)
    target_vel = np.asarray(table_eval["horizontal"]["guidance_target"]["velocity"], dtype=np.float64)
    target_state = np.concatenate([target_pos, np.zeros(11, dtype=np.float64)])
    eval_cfg = table_eval.get("evaluation", {})
    handoff_cfg = dict(eval_cfg.get("handoff_window", {}))
    tvc_cfg = dict(eval_cfg.get("tvc_metrics", {}))
    switch_deadzone_deg = float(tvc_cfg.get("switch_deadzone_deg", 0.05))
    switch_min_dwell_steps = int(max(1, tvc_cfg.get("switch_min_dwell_steps", 2)))

    episode_rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for ep in range(int(episodes)):
        rollout = _single_rollout(env, model, seed=int(seed + ep))
        info = rollout["info"]
        terminal_state, terminal_euler = _terminal_state_and_euler(info)
        initial_state = np.asarray(rollout["initial_state_vector"], dtype=np.float64)
        trajectory_rows = list(rollout.get("trajectory_rows", []))

        success = bool(info.get("success", False))
        if success:
            reason = "success"
        else:
            reason = info.get("failure_reason") or info.get("raw_failure_reason") or "unknown"

        pos_err = terminal_position_error(terminal_state, target_state)
        vel_err = terminal_velocity_error(terminal_state, target_vel)
        att_err = terminal_attitude_error(terminal_euler, target_theta_deg=-90.0)
        omega_norm = terminal_angular_rate(terminal_state)
        fuel_used = fuel_consumption(float(initial_state[13]), float(terminal_state[13]))
        tvc_stats = _trajectory_tvc_stats(
            trajectory_rows,
            switch_deadzone_deg=switch_deadzone_deg,
            switch_min_dwell_steps=switch_min_dwell_steps,
        )
        if trajectory_rows:
            omega_max_deg_s = float(
                max(
                    np.rad2deg(
                        np.linalg.norm(
                            [
                                float(r.get("wx", 0.0)),
                                float(r.get("wy", 0.0)),
                                float(r.get("wz", 0.0)),
                            ]
                        )
                    )
                    for r in trajectory_rows
                )
            )
        else:
            omega_max_deg_s = 999.0
        handoff_window_success = _trajectory_handoff_window_success(
            trajectory_rows,
            env.horizontal_task.success_window,
            handoff_cfg,
        )

        episode_rows.append(
            {
                "episode": int(ep + 1),
                "reward": float(rollout["episode_reward"]),
                "success": bool(success),
                "failure_reason": str(reason),
                "terminal_position_error": float(pos_err),
                "terminal_velocity_error": float(vel_err),
                "terminal_attitude_error": float(att_err),
                "terminal_angular_rate": float(omega_norm),
                "max_angular_rate_deg_s": float(omega_max_deg_s),
                "fuel_consumption": float(fuel_used),
                "tvc_switch_count": float(tvc_stats["tvc_switch_count"]),
                "tvc_jitter": float(tvc_stats["tvc_jitter"]),
                "tvc_rate": float(tvc_stats["tvc_rate"]),
                "handoff_window_success": bool(handoff_window_success),
                "k_damp": float(k_damp),
            }
        )
        results.append({"success": bool(success), "handoff_window_success": bool(handoff_window_success)})

    episodes_df = pd.DataFrame(episode_rows)
    episodes_df.to_csv(eval_dir / "episode_metrics.csv", index=False)

    success_rate = compute_success_rate(results)
    handoff_window_success_rate = float(np.mean(episodes_df["handoff_window_success"].astype(np.float64))) if not episodes_df.empty else 0.0
    success_subset = episodes_df[episodes_df["success"] == True]  # noqa: E712
    stat_df = success_subset if not success_subset.empty else episodes_df
    summary = collect_metrics(
        success_rate=success_rate,
        pos_err=float(episodes_df["terminal_position_error"].mean()),
        vel_err=float(episodes_df["terminal_velocity_error"].mean()),
        att_err=float(episodes_df["terminal_attitude_error"].mean()),
        omega_norm=float(episodes_df["terminal_angular_rate"].mean()),
        fuel_used=float(episodes_df["fuel_consumption"].mean()),
        k_damp=float(k_damp),
    )
    summary["tvc_switch_count"] = float(stat_df["tvc_switch_count"].mean()) if not stat_df.empty else 999.0
    summary["tvc_jitter"] = float(stat_df["tvc_jitter"].mean()) if not stat_df.empty else 999.0
    summary["tvc_rate"] = float(stat_df["tvc_rate"].mean()) if not stat_df.empty else 999.0
    summary["max_angular_rate_deg_s"] = float(stat_df["max_angular_rate_deg_s"].mean()) if not stat_df.empty else 999.0
    summary["terminal_angular_rate_deg_s"] = float(np.rad2deg(summary["terminal_angular_rate"]))
    summary["handoff_window_success_rate"] = float(handoff_window_success_rate)
    selection_cfg = _selection_cfg()
    summary["composite_score"] = _composite_eval_score(summary, selection_cfg)
    summary["model_path"] = str(model_path)
    summary["episodes"] = int(episodes)
    summary["seed"] = int(seed)
    summary["round_index"] = int(round_index)

    save_report(summary, eval_dir, title=f"Horizontal Round {round_index} Evaluation")
    pd.DataFrame([summary]).to_csv(eval_dir / "metrics.csv", index=False)
    (eval_dir / "config.json").write_text(
        json.dumps(
            {
                "episodes": int(episodes),
                "seed": int(seed),
                "round_index": int(round_index),
                "k_damp": float(k_damp),
                "model_path": str(model_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def _update_best_model_if_needed(
    *,
    eval_summary: dict[str, Any],
    current_best_score: float,
    current_best_success_rate: float,
    model_path: str,
    round_index: int,
    attempt_index: int,
    k_damp: float,
) -> tuple[float, float, str]:
    """Update store/best snapshot and return new best state."""
    success_rate = float(eval_summary.get("success_rate", 0.0))
    selection_cfg = _selection_cfg()
    composite_score = _composite_eval_score(eval_summary, selection_cfg)
    use_composite = bool(selection_cfg.get("use_composite_score", True))

    if use_composite:
        better = bool(
            (composite_score > current_best_score + 1.0e-12)
            or (
                abs(composite_score - current_best_score) <= 1.0e-12
                and success_rate > current_best_success_rate
            )
        )
    else:
        better = bool(success_rate > current_best_success_rate)

    if not better:
        return current_best_score, current_best_success_rate, ""

    best_dir = PROJECT_ROOT / "store/best/horizontal"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_model_dst = best_dir / "best_model.zip"
    copy_best_model(Path(model_path), best_model_dst)
    best_info = {
        "best_success_rate": float(success_rate),
        "best_composite_score": float(composite_score),
        "selection_cfg": selection_cfg,
        "best_model_path": str(best_model_dst),
        "source_model_path": str(model_path),
        "round_index": int(round_index),
        "attempt_index": int(attempt_index),
        "k_damp": float(k_damp),
    }
    (best_dir / "best_info.json").write_text(json.dumps(best_info, ensure_ascii=False, indent=2), encoding="utf-8")
    return float(composite_score), float(success_rate), str(model_path)


def _save_checkpoint_metadata(train_result: TrainRoundResult, eval_summary: dict[str, Any], seed: int) -> Path:
    ckpt_dir = Path(train_result.save_dir) / "checkpoints"
    metadata = {
        "episode": int(train_result.episodes_finished),
        "reward": float(train_result.mean_episode_reward),
        "success_rate": float(eval_summary.get("success_rate", 0.0)),
        "composite_score": float(eval_summary.get("composite_score", 0.0)),
        "tvc_switch_count": float(eval_summary.get("tvc_switch_count", 0.0)),
        "tvc_jitter": float(eval_summary.get("tvc_jitter", 0.0)),
        "tvc_rate": float(eval_summary.get("tvc_rate", 0.0)),
        "handoff_window_success_rate": float(eval_summary.get("handoff_window_success_rate", 0.0)),
        "config_path": str(train_result.config_path),
        "seed": int(seed),
        "model_path": str(train_result.model_path),
        "k_damp": float(train_result.k_damp),
        "round_index": int(train_result.round_index),
        "attempt_index": int(train_result.attempt_index),
    }
    meta_path = ckpt_dir / f"horizontal_round{train_result.round_index}_attempt{train_result.attempt_index}_metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def run_stage1_anneal(
    target_k: float | None = None,
    timesteps_per_round: int | None = None,
    seed: int | None = None,
    formal_eval_episodes: int | None = None,
    max_attempts_per_k: int = 3,
) -> dict[str, Any]:
    train_cfg = load_yaml("config/train/sac_horizontal.yaml")
    eval_cfg = _load_training_eval_table()["evaluation"]

    run_seed = int(train_cfg.get("seed", 42) if seed is None else seed)
    total_timesteps = int(train_cfg["run"]["total_timesteps"] if timesteps_per_round is None else timesteps_per_round)
    eval_episodes = int(eval_cfg["formal_mc_episodes"] if formal_eval_episodes is None else formal_eval_episodes)
    pass_threshold = float(eval_cfg["success_rate_threshold"])
    handoff_pass_threshold = float(eval_cfg.get("handoff_window_success_rate_threshold", 0.0))
    max_omega_deg_s_threshold = float(eval_cfg.get("max_angular_rate_deg_s_threshold", 1.0e9))

    schedule = _load_damping_schedule()
    if target_k is not None:
        clipped: list[float] = []
        for k in schedule:
            clipped.append(float(k))
            if float(k) <= float(target_k):
                break
        schedule = clipped

    prev_model_path: str | None = None
    best_selection_score = -1.0e12
    best_success_rate = -1.0
    best_model_path: str | None = None
    all_results: list[dict[str, Any]] = []

    for round_index, k_damp in enumerate(schedule):
        round_passed = False
        for attempt_index in range(int(max_attempts_per_k)):
            local_seed = int(run_seed + round_index * 100 + attempt_index)
            train_result = train_horizontal_round(
                round_index=round_index,
                k_damp=k_damp,
                total_timesteps=total_timesteps,
                seed=local_seed,
                attempt_index=attempt_index,
                init_model_path=prev_model_path,
            )

            eval_summary = evaluate_horizontal_model(
                model_path=train_result.model_path,
                round_index=round_index,
                k_damp=k_damp,
                episodes=eval_episodes,
                seed=int(run_seed + 50000 + round_index * 100 + attempt_index),
            )
            _save_checkpoint_metadata(train_result, eval_summary, seed=local_seed)

            success_rate = float(eval_summary.get("success_rate", 0.0))
            handoff_sr = float(eval_summary.get("handoff_window_success_rate", 0.0))
            max_omega_deg_s = float(eval_summary.get("max_angular_rate_deg_s", 999.0))
            eval_passed = bool(
                success_rate >= pass_threshold
                and handoff_sr >= handoff_pass_threshold
                and max_omega_deg_s <= max_omega_deg_s_threshold
            )
            combined = asdict(train_result)
            combined["eval_success_rate"] = success_rate
            combined["eval_composite_score"] = float(eval_summary.get("composite_score", 0.0))
            combined["eval_tvc_switch_count"] = float(eval_summary.get("tvc_switch_count", 0.0))
            combined["eval_tvc_jitter"] = float(eval_summary.get("tvc_jitter", 0.0))
            combined["eval_tvc_rate"] = float(eval_summary.get("tvc_rate", 0.0))
            combined["eval_handoff_window_success_rate"] = float(eval_summary.get("handoff_window_success_rate", 0.0))
            combined["eval_max_angular_rate_deg_s"] = float(max_omega_deg_s)
            combined["eval_passed"] = bool(eval_passed)
            all_results.append(combined)

            best_selection_score, best_success_rate, updated_best_model_source = _update_best_model_if_needed(
                eval_summary=eval_summary,
                current_best_score=best_selection_score,
                current_best_success_rate=best_success_rate,
                model_path=str(train_result.model_path),
                round_index=int(round_index),
                attempt_index=int(attempt_index),
                k_damp=float(k_damp),
            )
            if updated_best_model_source:
                best_model_path = updated_best_model_source

            prev_model_path = str(train_result.model_path)
            if eval_passed:
                round_passed = True
                break

        if not round_passed:
            return {
                "status": "stopped",
                "reason": f"round_{round_index}_k_{k_damp}_below_threshold",
                "threshold": float(pass_threshold),
                "handoff_window_success_rate_threshold": float(handoff_pass_threshold),
                "max_angular_rate_deg_s_threshold": float(max_omega_deg_s_threshold),
                "best_model_path": best_model_path,
                "best_selection_score": float(best_selection_score),
                "best_success_rate": float(best_success_rate),
                "results": all_results,
            }

    return {
        "status": "completed",
        "threshold": float(pass_threshold),
        "handoff_window_success_rate_threshold": float(handoff_pass_threshold),
        "max_angular_rate_deg_s_threshold": float(max_omega_deg_s_threshold),
        "best_model_path": best_model_path,
        "best_selection_score": float(best_selection_score),
        "best_success_rate": float(best_success_rate),
        "results": all_results,
    }


def run_stage1_fixed_k_until_converged(
    *,
    k_damp: float = 4.0,
    timesteps_per_iter: int | None = None,
    seed: int | None = None,
    round_index: int = 0,
    init_model_path: str | None = None,
    smoke_eval_episodes: int = 3,
    smoke_success_threshold: float = 1.0,
    stable_passes_required: int = 3,
    max_iters: int = 30,
    final_eval_episodes: int = 100,
    run_final_eval: bool = True,
) -> dict[str, Any]:
    """Train at fixed damping k until stable smoke success, then run formal evaluation once."""
    train_cfg = load_yaml("config/train/sac_horizontal.yaml")
    eval_cfg = _load_training_eval_table()["evaluation"]

    run_seed = int(train_cfg.get("seed", 42) if seed is None else seed)
    total_timesteps = int(train_cfg["run"]["total_timesteps"] if timesteps_per_iter is None else timesteps_per_iter)
    formal_eval_episodes = int(final_eval_episodes if final_eval_episodes is not None else eval_cfg["formal_mc_episodes"])
    handoff_pass_threshold = float(eval_cfg.get("handoff_window_success_rate_threshold", 0.0))
    max_omega_deg_s_threshold = float(eval_cfg.get("max_angular_rate_deg_s_threshold", 1.0e9))

    eval_prefix = f"horizontal{int(round_index)}"

    prev_model_path: str | None = init_model_path
    best_smoke_score = -1.0e12
    best_smoke_rate = -1.0
    best_model_path: str | None = None
    stable_consecutive = 0
    converged = False
    iteration_results: list[dict[str, Any]] = []

    for iter_idx in range(int(max_iters)):
        local_seed = int(run_seed + iter_idx)
        train_result = train_horizontal_round(
            round_index=int(round_index),
            k_damp=float(k_damp),
            total_timesteps=total_timesteps,
            seed=local_seed,
            attempt_index=iter_idx,
            init_model_path=prev_model_path,
        )

        smoke_summary = evaluate_horizontal_model(
            model_path=train_result.model_path,
            round_index=int(round_index),
            k_damp=float(k_damp),
            episodes=int(smoke_eval_episodes),
            seed=int(run_seed + 70000 + iter_idx),
            eval_tag=f"{eval_prefix}smoke_iter{iter_idx:03d}",
        )
        _save_checkpoint_metadata(train_result, smoke_summary, seed=local_seed)

        smoke_rate = float(smoke_summary.get("success_rate", 0.0))
        smoke_handoff = float(smoke_summary.get("handoff_window_success_rate", 0.0))
        smoke_max_omega = float(smoke_summary.get("max_angular_rate_deg_s", 999.0))
        smoke_passed = bool(
            smoke_rate >= float(smoke_success_threshold)
            and smoke_handoff >= handoff_pass_threshold
            and smoke_max_omega <= max_omega_deg_s_threshold
        )
        stable_consecutive = int(stable_consecutive + 1) if smoke_passed else 0

        best_smoke_score, best_smoke_rate, updated_best_model_source = _update_best_model_if_needed(
            eval_summary=smoke_summary,
            current_best_score=best_smoke_score,
            current_best_success_rate=best_smoke_rate,
            model_path=str(train_result.model_path),
            round_index=int(round_index),
            attempt_index=int(iter_idx),
            k_damp=float(k_damp),
        )
        if updated_best_model_source:
            best_model_path = updated_best_model_source

        iteration_row = asdict(train_result)
        iteration_row.update(
            {
                "smoke_eval_episodes": int(smoke_eval_episodes),
                "smoke_success_rate": float(smoke_rate),
                "smoke_composite_score": float(smoke_summary.get("composite_score", 0.0)),
                "smoke_success_threshold": float(smoke_success_threshold),
                "smoke_handoff_window_success_rate": float(smoke_handoff),
                "smoke_max_angular_rate_deg_s": float(smoke_max_omega),
                "smoke_passed": bool(smoke_passed),
                "stable_consecutive_passes": int(stable_consecutive),
                "stable_passes_required": int(stable_passes_required),
            }
        )
        iteration_results.append(iteration_row)

        prev_model_path = best_model_path or str(train_result.model_path)
        if stable_consecutive >= int(stable_passes_required):
            converged = True
            break

    final_summary: dict[str, Any] | None = None
    final_model_path = prev_model_path if prev_model_path else best_model_path
    if converged and run_final_eval and final_model_path:
        final_summary = evaluate_horizontal_model(
            model_path=final_model_path,
            round_index=int(round_index),
            k_damp=float(k_damp),
            episodes=int(formal_eval_episodes),
            seed=int(run_seed + 90000),
            eval_tag=f"{eval_prefix}test",
        )

    return {
        "status": "completed" if converged else "stopped",
        "reason": "stable_smoke_success" if converged else "max_iters_reached_without_stable_smoke_success",
        "k_damp": float(k_damp),
        "timesteps_per_iter": int(total_timesteps),
        "smoke_eval_episodes": int(smoke_eval_episodes),
        "smoke_success_threshold": float(smoke_success_threshold),
        "handoff_window_success_rate_threshold": float(handoff_pass_threshold),
        "max_angular_rate_deg_s_threshold": float(max_omega_deg_s_threshold),
        "stable_passes_required": int(stable_passes_required),
        "max_iters": int(max_iters),
        "best_smoke_selection_score": float(best_smoke_score),
        "best_smoke_success_rate": float(best_smoke_rate),
        "best_model_path": best_model_path,
        "final_model_path": final_model_path,
        "final_eval_episodes": int(formal_eval_episodes),
        "final_eval_summary": final_summary,
        "results": iteration_results,
    }
