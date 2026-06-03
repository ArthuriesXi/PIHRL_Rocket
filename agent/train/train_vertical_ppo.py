"""Train and evaluate the stage0 vertical PPO policy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_schedule_fn

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FALLBACK))

from agent.algorithms.ppo_builder import build_ppo
from env.core.constants import PROJECT_ROOT, load_yaml
from env.gym_envs.vertical_env import VerticalRocketEnv
from env.sampling.initial_vertical import sample_vertical_initial_sample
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


def _set_env_k_damp(env: VerticalRocketEnv, k_damp: float) -> None:
    env.env_cfg.k_damp = float(k_damp)
    env.env_raw_cfg.setdefault("control", {})
    env.env_raw_cfg["control"]["k_damp"] = float(k_damp)


def _max_steps_for_env(env: VerticalRocketEnv) -> int:
    denom = float(env.env_cfg.dt * env.env_cfg.frame_skip)
    if denom <= 0.0:
        return 1000
    return int(np.ceil(env.env_cfg.max_time / denom)) + 5


def _prepare_env_config(
    save_dir: Path,
    k_damp: float,
    policy_action_scale: tuple[float, float, float],
    residual_gain_thrust: float = 0.90,
    residual_gain_yaw: float = 1.00,
    residual_gain_pitch: float = 1.00,
    residual_deadband: float = 0.01,
    vertical_tvc_limit_deg: float | None = None,
    vertical_terminal_tvc_limit_deg: float | None = None,
    vertical_terminal_tvc_limit_start_y: float | None = None,
    vertical_terminal_tvc_limit_end_y: float | None = None,
    vertical_tvc_centering_start_y: float | None = None,
    vertical_tvc_centering_end_y: float | None = None,
    vertical_tvc_centering_min_gain: float | None = None,
    vertical_tvc_centering_power: float | None = None,
    vertical_guidance_zero_tvc: bool = False,
    vertical_guidance_tvc_blend: float | None = None,
    guidance_blend_initial: float = 1.0,
    guidance_blend_final: float = 1.0,
    policy_total_mix_initial: float = 0.0,
    policy_total_mix_final: float = 0.0,
    vertical_inherit_initial_action: bool = True,
    vertical_force_initial_action_on_first_step: bool = True,
) -> Path:
    cfg = load_yaml("config/env/vertical.yaml")
    cfg.setdefault("limits", {})
    cfg["limits"]["max_time"] = 20.0
    cfg.setdefault("control", {})
    cfg["control"]["k_damp"] = float(k_damp)
    # Stage0 uses PI-HRL residual control: guidance prior + PPO residual.
    cfg["control"]["guidance_blend_initial"] = float(guidance_blend_initial)
    cfg["control"]["guidance_blend_final"] = float(guidance_blend_final)
    cfg["control"]["policy_output_total_mix"] = 0.0
    cfg["control"]["policy_total_mix_initial"] = float(policy_total_mix_initial)
    cfg["control"]["policy_total_mix_final"] = float(policy_total_mix_final)
    cfg["control"]["residual_gain_initial"] = 1.0
    cfg["control"]["residual_gain_final"] = 1.0
    cfg["control"]["residual_gain_thrust"] = float(residual_gain_thrust)
    cfg["control"]["residual_gain_yaw"] = float(residual_gain_yaw)
    cfg["control"]["residual_gain_pitch"] = float(residual_gain_pitch)
    cfg["control"]["residual_deadband"] = float(residual_deadband)
    cfg["control"]["vertical_guidance_zero_tvc"] = bool(vertical_guidance_zero_tvc)
    if vertical_guidance_tvc_blend is not None:
        cfg["control"]["vertical_guidance_tvc_blend"] = float(vertical_guidance_tvc_blend)
    cfg["control"]["policy_action_scale"] = [float(v) for v in policy_action_scale]
    # Keep actuator filtering conservative but do not explicitly suppress correction authority.
    cfg["control"]["tvc_ema_alpha"] = 0.35
    cfg["control"]["action_rate_limit"] = 20.0
    cfg["control"]["tvc_rate_limit_deg_s"] = 1.0e9
    cfg["control"]["tvc_hold_deadband_deg"] = 0.0
    cfg["control"]["tvc_sign_hysteresis_deg"] = 0.0
    cfg["control"]["tvc_min_hold_steps"] = 0
    cfg["control"]["initial_tvc_from_guidance"] = True
    cfg["control"]["vertical_inherit_initial_action"] = bool(vertical_inherit_initial_action)
    cfg["control"]["vertical_force_initial_action_on_first_step"] = bool(vertical_force_initial_action_on_first_step)
    cfg["control"]["vertical_theta_fail_tolerance_deg"] = 0.4
    cfg["control"]["vertical_theta_fail_check_below_y"] = 23.0
    if vertical_tvc_limit_deg is not None:
        cfg["control"]["vertical_tvc_limit_deg"] = float(vertical_tvc_limit_deg)
    else:
        cfg["control"].pop("vertical_tvc_limit_deg", None)
    if vertical_terminal_tvc_limit_deg is not None:
        cfg["control"]["vertical_terminal_tvc_limit_deg"] = float(vertical_terminal_tvc_limit_deg)
    else:
        cfg["control"].pop("vertical_terminal_tvc_limit_deg", None)
    if vertical_terminal_tvc_limit_start_y is not None:
        cfg["control"]["vertical_terminal_tvc_limit_start_y"] = float(vertical_terminal_tvc_limit_start_y)
    else:
        cfg["control"].pop("vertical_terminal_tvc_limit_start_y", None)
    if vertical_terminal_tvc_limit_end_y is not None:
        cfg["control"]["vertical_terminal_tvc_limit_end_y"] = float(vertical_terminal_tvc_limit_end_y)
    else:
        cfg["control"].pop("vertical_terminal_tvc_limit_end_y", None)
    if vertical_tvc_centering_start_y is not None:
        cfg["control"]["vertical_tvc_centering_start_y"] = float(vertical_tvc_centering_start_y)
    if vertical_tvc_centering_end_y is not None:
        cfg["control"]["vertical_tvc_centering_end_y"] = float(vertical_tvc_centering_end_y)
    if vertical_tvc_centering_min_gain is not None:
        cfg["control"]["vertical_tvc_centering_min_gain"] = float(vertical_tvc_centering_min_gain)
    if vertical_tvc_centering_power is not None:
        cfg["control"]["vertical_tvc_centering_power"] = float(vertical_tvc_centering_power)
    out = save_dir / "env_config_used.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def _prepare_reward_config(
    save_dir: Path,
    *,
    vertical_smooth_lambda: float = 0.02,
    vertical_tvc_abs_lambda: float = 0.0,
    vertical_tvc_yaw_abs_lambda: float = 0.0,
    vertical_tvc_pitch_abs_lambda: float = 0.0,
    vertical_wy_abs_lambda: float = 0.0,
    vertical_tilt_weight: float = 420.0,
    vertical_angular_rate_weight: float = 80.0,
    vertical_gamma_roll_weight: float = 520.0,
    vertical_height_weight: float = 1200.0,
    vertical_velocity_weight: float = 2600.0,
) -> Path:
    cfg = load_yaml("config/tables/table_08_reward_weights.yaml")
    weights = cfg["reward_weights"]["vertical_weights"]
    # Vertical-focus profile: horizontal/attitude windows are already enforced
    # by success and failure checks, so Phi emphasizes terminal y/vy correction.
    # Only weights are tuned here; normalization scales are intentionally unchanged.
    weights["lateral_position"] = 180.0
    weights["vertical_height"] = float(vertical_height_weight)
    weights["lateral_velocity"] = 360.0
    weights["vertical_velocity"] = float(vertical_velocity_weight)
    weights["tilt_angle"] = float(vertical_tilt_weight)
    weights["angular_rate"] = float(vertical_angular_rate_weight)
    weights["gamma_roll"] = float(vertical_gamma_roll_weight)
    cfg["reward_weights"]["reward_terms"]["smoothness"]["vertical_lambda"] = float(vertical_smooth_lambda)
    cfg["reward_weights"]["reward_terms"]["smoothness"]["vertical_lambda_tvc_abs"] = float(vertical_tvc_abs_lambda)
    cfg["reward_weights"]["reward_terms"]["smoothness"]["vertical_lambda_tvc_yaw_abs"] = float(
        vertical_tvc_yaw_abs_lambda
    )
    cfg["reward_weights"]["reward_terms"]["smoothness"]["vertical_lambda_tvc_pitch_abs"] = float(
        vertical_tvc_pitch_abs_lambda
    )
    cfg["reward_weights"]["reward_terms"]["smoothness"]["vertical_lambda_wy_abs"] = float(vertical_wy_abs_lambda)
    cfg["reward_weights"]["phi_shaping"]["vertical"]["omega_soft_deg_s"] = 2.0
    cfg["reward_weights"]["phi_shaping"]["vertical"]["omega_excess_gain"] = 2.5
    cfg["reward_weights"]["phi_shaping"]["vertical"]["gamma_soft_deg"] = 1.0
    cfg["reward_weights"]["phi_shaping"]["vertical"]["gamma_excess_gain"] = 1.5
    cfg["reward_weights"]["phi_shaping"]["vertical"]["tilt_soft_deg"] = 2.0
    cfg["reward_weights"]["phi_shaping"]["vertical"]["tilt_excess_gain"] = 1.2
    out = save_dir / "reward_weights_used.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def _terminal_state_and_euler(info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    state_vec = np.asarray(info.get("state_vector", np.zeros(14, dtype=np.float64)), dtype=np.float64)
    euler_deg = np.asarray(info.get("euler_deg", [0.0, -90.0, 0.0]), dtype=np.float64)
    return state_vec, euler_deg


def _single_rollout(env: VerticalRocketEnv, model: PPO, seed: int) -> dict[str, Any]:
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
        "reset_info": reset_info,
        "info": info,
        "trajectory_rows": env.get_trajectory(),
    }


class EpisodeRecorder(BaseCallback):
    """Record per-episode training outcomes from SB3 infos."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self.n_envs = 1
        self.episode_id = 0
        self.current_rewards: list[float] = [0.0]
        self.records: list[dict[str, Any]] = []

    def _on_training_start(self) -> None:
        self.n_envs = int(self.training_env.num_envs)
        self.current_rewards = [0.0 for _ in range(self.n_envs)]

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards"))
        dones = np.asarray(self.locals.get("dones"))
        infos = self.locals.get("infos")
        if rewards.size == 0 or dones.size == 0 or infos is None:
            return True
        for idx in range(self.n_envs):
            self.current_rewards[idx] += float(rewards[idx])
            if not bool(dones[idx]):
                continue
            info = infos[idx]
            self.episode_id += 1
            success = bool(info.get("success", False))
            reason = "success" if success else info.get("failure_reason") or info.get("raw_failure_reason") or "unknown"
            self.records.append(
                {
                    "episode": int(self.episode_id),
                    "reward": float(self.current_rewards[idx]),
                    "success": bool(success),
                    "failure_reason": str(reason),
                    "k_damp": float(info.get("k_damp", np.nan)),
                }
            )
            self.current_rewards[idx] = 0.0
        return True


def evaluate_vertical_model(
    *,
    model_path: Path,
    env_config_path: Path,
    reward_config_path: Path,
    round_index: int,
    k_damp: float,
    episodes: int,
    seed: int,
    eval_tag: str,
) -> dict[str, Any]:
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(env_config_path)
    os.environ["PIHRL_REWARD_WEIGHTS_PATH"] = str(reward_config_path)
    eval_dir = PROJECT_ROOT / "store/eval/vertical" / eval_tag
    eval_dir.mkdir(parents=True, exist_ok=True)

    env = VerticalRocketEnv(require_dataset=True)
    _set_env_k_damp(env, float(k_damp))
    model = PPO.load(str(model_path), env=env)
    target_pos = env.vertical_task.target_position
    target_vel = env.vertical_task.target_velocity
    target_state = np.concatenate([target_pos, np.zeros(11, dtype=np.float64)])

    rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    first_success_trajectory: list[dict[str, Any]] | None = None
    for ep in range(int(episodes)):
        rollout = _single_rollout(env, model, seed=int(seed + ep))
        info = rollout["info"]
        terminal_state, terminal_euler = _terminal_state_and_euler(info)
        initial_state = np.asarray(rollout["initial_state_vector"], dtype=np.float64)
        success = bool(info.get("success", False))
        reason = "success" if success else info.get("failure_reason") or info.get("raw_failure_reason") or "unknown"
        if success and first_success_trajectory is None:
            first_success_trajectory = list(rollout["trajectory_rows"])
        row = {
            "episode": int(ep + 1),
            "reward": float(rollout["episode_reward"]),
            "success": bool(success),
            "failure_reason": str(reason),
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
            "k_damp": float(k_damp),
        }
        rows.append(row)
        results.append({"success": bool(success)})

    episodes_df = pd.DataFrame(rows)
    episodes_df.to_csv(eval_dir / "episode_metrics.csv", index=False)
    if first_success_trajectory is not None:
        write_trajectory_csv(first_success_trajectory, eval_dir / "success_case_trajectory.csv")

    success_rate = compute_success_rate(results)
    stat_df = episodes_df[episodes_df["success"] == True]  # noqa: E712
    if stat_df.empty:
        stat_df = episodes_df
    summary = collect_metrics(
        success_rate=float(success_rate),
        pos_err=float(episodes_df["terminal_position_error"].mean()),
        vel_err=float(episodes_df["terminal_velocity_error"].mean()),
        att_err=float(episodes_df["terminal_attitude_error"].mean()),
        omega_norm=float(episodes_df["terminal_angular_rate"].mean()),
        fuel_used=float(episodes_df["fuel_consumption"].mean()),
        k_damp=float(k_damp),
    )
    summary["success_terminal_position_error"] = float(stat_df["terminal_position_error"].mean()) if not stat_df.empty else 999.0
    summary["success_terminal_velocity_error"] = float(stat_df["terminal_velocity_error"].mean()) if not stat_df.empty else 999.0
    summary["success_terminal_attitude_error"] = float(stat_df["terminal_attitude_error"].mean()) if not stat_df.empty else 999.0
    summary["episodes"] = int(episodes)
    summary["seed"] = int(seed)
    summary["round_index"] = int(round_index)
    summary["model_path"] = str(model_path)
    summary["env_config_path"] = str(env_config_path)
    summary["reward_config_path"] = str(reward_config_path)
    save_report(summary, eval_dir, title=f"Vertical Round {round_index} Evaluation")
    pd.DataFrame([summary]).to_csv(eval_dir / "metrics.csv", index=False)
    (eval_dir / "config.json").write_text(
        json.dumps(
            {
                "episodes": int(episodes),
                "seed": int(seed),
                "round_index": int(round_index),
                "k_damp": float(k_damp),
                "model_path": str(model_path),
                "env_config_path": str(env_config_path),
                "reward_config_path": str(reward_config_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    env.close()
    return summary


def train_vertical(
    *,
    round_index: int,
    k_damp: float,
    total_timesteps: int,
    seed: int,
    init_model_path: Path | None = None,
    init_action_bias: tuple[float, float, float] | None = None,
    policy_action_scale: tuple[float, float, float] = (1.0, 0.08, 0.08),
    learning_rate: float | None = None,
    vertical_smooth_lambda: float = 0.02,
    vertical_tvc_abs_lambda: float = 0.0,
    vertical_tvc_yaw_abs_lambda: float = 0.0,
    vertical_tvc_pitch_abs_lambda: float = 0.0,
    vertical_wy_abs_lambda: float = 0.0,
    vertical_tilt_weight: float = 420.0,
    vertical_angular_rate_weight: float = 80.0,
    vertical_gamma_roll_weight: float = 520.0,
    vertical_height_weight: float = 1200.0,
    vertical_velocity_weight: float = 2600.0,
    residual_gain_thrust: float = 0.90,
    residual_gain_yaw: float = 1.00,
    residual_gain_pitch: float = 1.00,
    residual_deadband: float = 0.01,
    vertical_tvc_limit_deg: float | None = None,
    vertical_terminal_tvc_limit_deg: float | None = None,
    vertical_terminal_tvc_limit_start_y: float | None = None,
    vertical_terminal_tvc_limit_end_y: float | None = None,
    vertical_tvc_centering_start_y: float | None = None,
    vertical_tvc_centering_end_y: float | None = None,
    vertical_tvc_centering_min_gain: float | None = None,
    vertical_tvc_centering_power: float | None = None,
    vertical_guidance_zero_tvc: bool = False,
    vertical_guidance_tvc_blend: float | None = None,
    guidance_blend_initial: float = 1.0,
    guidance_blend_final: float = 1.0,
    policy_total_mix_initial: float = 0.0,
    policy_total_mix_final: float = 0.0,
    vertical_inherit_initial_action: bool = True,
    vertical_force_initial_action_on_first_step: bool = True,
) -> dict[str, Any]:
    cfg_path = "config/train/ppo_vertical.yaml"
    cfg = load_yaml(cfg_path)
    save_dir = PROJECT_ROOT / f"store/train/vertical/vertical{round_index}train"
    checkpoint_dir = save_dir / "checkpoints"
    figures_dir = save_dir / "figures"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    env_config_path = _prepare_env_config(
        save_dir,
        k_damp,
        policy_action_scale,
        residual_gain_thrust=float(residual_gain_thrust),
        residual_gain_yaw=float(residual_gain_yaw),
        residual_gain_pitch=float(residual_gain_pitch),
        residual_deadband=float(residual_deadband),
        vertical_tvc_limit_deg=(None if vertical_tvc_limit_deg is None else float(vertical_tvc_limit_deg)),
        vertical_terminal_tvc_limit_deg=(
            None if vertical_terminal_tvc_limit_deg is None else float(vertical_terminal_tvc_limit_deg)
        ),
        vertical_terminal_tvc_limit_start_y=(
            None if vertical_terminal_tvc_limit_start_y is None else float(vertical_terminal_tvc_limit_start_y)
        ),
        vertical_terminal_tvc_limit_end_y=(
            None if vertical_terminal_tvc_limit_end_y is None else float(vertical_terminal_tvc_limit_end_y)
        ),
        vertical_tvc_centering_start_y=(
            None if vertical_tvc_centering_start_y is None else float(vertical_tvc_centering_start_y)
        ),
        vertical_tvc_centering_end_y=(
            None if vertical_tvc_centering_end_y is None else float(vertical_tvc_centering_end_y)
        ),
        vertical_tvc_centering_min_gain=(
            None if vertical_tvc_centering_min_gain is None else float(vertical_tvc_centering_min_gain)
        ),
        vertical_tvc_centering_power=(
            None if vertical_tvc_centering_power is None else float(vertical_tvc_centering_power)
        ),
        vertical_guidance_zero_tvc=bool(vertical_guidance_zero_tvc),
        vertical_guidance_tvc_blend=(None if vertical_guidance_tvc_blend is None else float(vertical_guidance_tvc_blend)),
        guidance_blend_initial=float(guidance_blend_initial),
        guidance_blend_final=float(guidance_blend_final),
        policy_total_mix_initial=float(policy_total_mix_initial),
        policy_total_mix_final=float(policy_total_mix_final),
        vertical_inherit_initial_action=bool(vertical_inherit_initial_action),
        vertical_force_initial_action_on_first_step=bool(vertical_force_initial_action_on_first_step),
    )
    reward_config_path = _prepare_reward_config(
        save_dir,
        vertical_smooth_lambda=float(vertical_smooth_lambda),
        vertical_tvc_abs_lambda=float(vertical_tvc_abs_lambda),
        vertical_tvc_yaw_abs_lambda=float(vertical_tvc_yaw_abs_lambda),
        vertical_tvc_pitch_abs_lambda=float(vertical_tvc_pitch_abs_lambda),
        vertical_wy_abs_lambda=float(vertical_wy_abs_lambda),
        vertical_tilt_weight=float(vertical_tilt_weight),
        vertical_angular_rate_weight=float(vertical_angular_rate_weight),
        vertical_gamma_roll_weight=float(vertical_gamma_roll_weight),
        vertical_height_weight=float(vertical_height_weight),
        vertical_velocity_weight=float(vertical_velocity_weight),
    )
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(env_config_path)
    os.environ["PIHRL_REWARD_WEIGHTS_PATH"] = str(reward_config_path)
    latest_sample_probe = sample_vertical_initial_sample(seed=int(seed), require_dataset=True)
    latest_sample_source_path = str(latest_sample_probe.source_path)
    latest_sample_probe_index = int(latest_sample_probe.source_index)

    run_cfg = dict(cfg)
    run_cfg["seed"] = int(seed)
    run_cfg["k_damp"] = float(k_damp)
    run_cfg["round_index"] = int(round_index)
    run_cfg["init_model_path"] = str(init_model_path or "")
    run_cfg["init_action_bias"] = list(init_action_bias) if init_action_bias is not None else []
    run_cfg["policy_action_scale"] = [float(v) for v in policy_action_scale]
    run_cfg["vertical_smooth_lambda"] = float(vertical_smooth_lambda)
    run_cfg["vertical_tvc_abs_lambda"] = float(vertical_tvc_abs_lambda)
    run_cfg["vertical_tvc_yaw_abs_lambda"] = float(vertical_tvc_yaw_abs_lambda)
    run_cfg["vertical_tvc_pitch_abs_lambda"] = float(vertical_tvc_pitch_abs_lambda)
    run_cfg["vertical_wy_abs_lambda"] = float(vertical_wy_abs_lambda)
    run_cfg["vertical_tilt_weight"] = float(vertical_tilt_weight)
    run_cfg["vertical_angular_rate_weight"] = float(vertical_angular_rate_weight)
    run_cfg["vertical_gamma_roll_weight"] = float(vertical_gamma_roll_weight)
    run_cfg["vertical_height_weight"] = float(vertical_height_weight)
    run_cfg["vertical_velocity_weight"] = float(vertical_velocity_weight)
    run_cfg["residual_gain_thrust"] = float(residual_gain_thrust)
    run_cfg["residual_gain_yaw"] = float(residual_gain_yaw)
    run_cfg["residual_gain_pitch"] = float(residual_gain_pitch)
    run_cfg["residual_deadband"] = float(residual_deadband)
    run_cfg["vertical_tvc_limit_deg"] = None if vertical_tvc_limit_deg is None else float(vertical_tvc_limit_deg)
    run_cfg["vertical_terminal_tvc_limit_deg"] = (
        None if vertical_terminal_tvc_limit_deg is None else float(vertical_terminal_tvc_limit_deg)
    )
    run_cfg["vertical_terminal_tvc_limit_start_y"] = (
        None if vertical_terminal_tvc_limit_start_y is None else float(vertical_terminal_tvc_limit_start_y)
    )
    run_cfg["vertical_terminal_tvc_limit_end_y"] = (
        None if vertical_terminal_tvc_limit_end_y is None else float(vertical_terminal_tvc_limit_end_y)
    )
    run_cfg["vertical_tvc_centering_start_y"] = (
        None if vertical_tvc_centering_start_y is None else float(vertical_tvc_centering_start_y)
    )
    run_cfg["vertical_tvc_centering_end_y"] = (
        None if vertical_tvc_centering_end_y is None else float(vertical_tvc_centering_end_y)
    )
    run_cfg["vertical_tvc_centering_min_gain"] = (
        None if vertical_tvc_centering_min_gain is None else float(vertical_tvc_centering_min_gain)
    )
    run_cfg["vertical_tvc_centering_power"] = (
        None if vertical_tvc_centering_power is None else float(vertical_tvc_centering_power)
    )
    run_cfg["vertical_guidance_zero_tvc"] = bool(vertical_guidance_zero_tvc)
    run_cfg["vertical_guidance_tvc_blend"] = (
        None if vertical_guidance_tvc_blend is None else float(vertical_guidance_tvc_blend)
    )
    run_cfg["guidance_blend_initial"] = float(guidance_blend_initial)
    run_cfg["guidance_blend_final"] = float(guidance_blend_final)
    run_cfg["policy_total_mix_initial"] = float(policy_total_mix_initial)
    run_cfg["policy_total_mix_final"] = float(policy_total_mix_final)
    run_cfg["vertical_inherit_initial_action"] = bool(vertical_inherit_initial_action)
    run_cfg["vertical_force_initial_action_on_first_step"] = bool(vertical_force_initial_action_on_first_step)
    if learning_rate is not None:
        run_cfg.setdefault("model", {})
        run_cfg["model"]["learning_rate"] = float(learning_rate)
    run_cfg["env_config_used"] = str(env_config_path)
    run_cfg["reward_config_used"] = str(reward_config_path)
    run_cfg["stage0_dataset_source"] = latest_sample_source_path
    run_cfg["stage0_dataset_probe_index"] = int(latest_sample_probe_index)
    run_cfg.setdefault("run", {})
    run_cfg["run"]["total_timesteps"] = int(total_timesteps)
    (save_dir / "config.json").write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    env = VerticalRocketEnv(require_dataset=True)
    _set_env_k_damp(env, float(k_damp))
    if init_model_path is not None:
        model = PPO.load(str(init_model_path), env=env, seed=int(seed))
    else:
        model = build_ppo(env, cfg_path)
        model.seed = int(seed)
    if init_action_bias is not None:
        bias = np.clip(np.asarray(init_action_bias, dtype=np.float32).reshape(3), -1.0, 1.0)
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.copy_(torch.as_tensor(bias, dtype=model.policy.action_net.bias.dtype))
        metrics_bias = ",".join(f"{float(v):.4f}" for v in bias)
    else:
        metrics_bias = ""
    if learning_rate is not None:
        model.learning_rate = float(learning_rate)
        model.lr_schedule = get_schedule_fn(float(learning_rate))

    callback = EpisodeRecorder()
    start_t = time.time()
    model.learn(total_timesteps=int(total_timesteps), callback=callback, log_interval=10, reset_num_timesteps=init_model_path is None)
    elapsed = float(time.time() - start_t)

    model_path = checkpoint_dir / f"vertical_round{round_index}_model.zip"
    model.save(str(model_path))

    train_rollout = _single_rollout(env, model, seed=int(seed + 10000))
    write_trajectory_csv(train_rollout["trajectory_rows"], save_dir / "trajectory.csv")
    pd.DataFrame(callback.records).to_csv(save_dir / "episode_rewards.csv", index=False)
    metrics = {
        "round_index": int(round_index),
        "k_damp": float(k_damp),
        "seed": int(seed),
        "total_timesteps": int(total_timesteps),
        "episodes_finished": int(len(callback.records)),
        "train_success_rate": float(np.mean([r["success"] for r in callback.records])) if callback.records else 0.0,
        "mean_episode_reward": float(np.mean([r["reward"] for r in callback.records])) if callback.records else 0.0,
        "model_path": str(model_path),
        "env_config_path": str(env_config_path),
        "reward_config_path": str(reward_config_path),
        "wall_time_sec": float(elapsed),
        "init_action_bias": metrics_bias,
        "policy_action_scale": ",".join(f"{float(v):.4f}" for v in policy_action_scale),
        "learning_rate": float(learning_rate) if learning_rate is not None else "",
        "stage0_dataset_source": latest_sample_source_path,
        "stage0_dataset_probe_index": int(latest_sample_probe_index),
    }
    pd.DataFrame([metrics]).to_csv(save_dir / "metrics.csv", index=False)
    no_guidance_mode = bool(abs(float(guidance_blend_initial)) < 1.0e-12 and abs(float(guidance_blend_final)) < 1.0e-12)
    control_line = (
        "- control: end-to-end PPO (guidance disabled, u_base=0, policy drives residual chain)"
        if no_guidance_mode
        else "- control: guidance u_base + PPO residual u_res"
    )
    (save_dir / "README.md").write_text(
        "\n".join(
            [
                "# Vertical Stage Training",
                "",
                f"- round_index: {round_index}",
                "- algorithm: PPO",
                f"- k_damp: {k_damp}",
                "- initial_source: store/datasets/stage0_initial_samples/",
                f"- stage0_dataset_source: {latest_sample_source_path}",
                f"- stage0_dataset_probe_index: {int(latest_sample_probe_index)}",
                (
                    "- initial_action: inherited from stage1 terminal u_actual"
                    if bool(vertical_inherit_initial_action)
                    else "- initial_action: not inherited (actuator reset, policy/guidance compute from zero-memory)"
                ),
                control_line,
                f"- policy_action_scale: {list(policy_action_scale)}",
                f"- vertical_smooth_lambda: {float(vertical_smooth_lambda)}",
                f"- vertical_tvc_abs_lambda: {float(vertical_tvc_abs_lambda)}",
                f"- vertical_tvc_yaw_abs_lambda: {float(vertical_tvc_yaw_abs_lambda)}",
                f"- vertical_tvc_pitch_abs_lambda: {float(vertical_tvc_pitch_abs_lambda)}",
                f"- vertical_wy_abs_lambda: {float(vertical_wy_abs_lambda)}",
                f"- vertical_tilt_weight: {float(vertical_tilt_weight)}",
                f"- vertical_angular_rate_weight: {float(vertical_angular_rate_weight)}",
                f"- vertical_gamma_roll_weight: {float(vertical_gamma_roll_weight)}",
                f"- vertical_height_weight: {float(vertical_height_weight)}",
                f"- vertical_velocity_weight: {float(vertical_velocity_weight)}",
                f"- residual_gain_thrust: {float(residual_gain_thrust)}",
                f"- residual_gain_yaw: {float(residual_gain_yaw)}",
                f"- residual_gain_pitch: {float(residual_gain_pitch)}",
                f"- residual_deadband: {float(residual_deadband)}",
                f"- vertical_tvc_limit_deg: {vertical_tvc_limit_deg}",
                f"- vertical_terminal_tvc_limit_deg: {vertical_terminal_tvc_limit_deg}",
                f"- vertical_terminal_tvc_limit_start_y: {vertical_terminal_tvc_limit_start_y}",
                f"- vertical_terminal_tvc_limit_end_y: {vertical_terminal_tvc_limit_end_y}",
                f"- vertical_tvc_centering_start_y: {vertical_tvc_centering_start_y}",
                f"- vertical_tvc_centering_end_y: {vertical_tvc_centering_end_y}",
                f"- vertical_tvc_centering_min_gain: {vertical_tvc_centering_min_gain}",
                f"- vertical_tvc_centering_power: {vertical_tvc_centering_power}",
                f"- vertical_guidance_zero_tvc: {bool(vertical_guidance_zero_tvc)}",
                f"- vertical_guidance_tvc_blend: {vertical_guidance_tvc_blend}",
                f"- guidance_blend_initial: {float(guidance_blend_initial)}",
                f"- guidance_blend_final: {float(guidance_blend_final)}",
                f"- policy_total_mix_initial: {float(policy_total_mix_initial)}",
                f"- policy_total_mix_final: {float(policy_total_mix_final)}",
                f"- vertical_inherit_initial_action: {bool(vertical_inherit_initial_action)}",
                f"- vertical_force_initial_action_on_first_step: {bool(vertical_force_initial_action_on_first_step)}",
                f"- total_timesteps: {total_timesteps}",
                f"- seed: {seed}",
            ]
        ),
        encoding="utf-8",
    )
    env.close()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round-index", type=int, default=0)
    parser.add_argument("--k-damp", type=float, default=1.0)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=230000)
    parser.add_argument("--init-model-path", type=Path, default=None)
    parser.add_argument("--init-action-bias", type=float, nargs=3, default=None)
    parser.add_argument("--policy-action-scale", type=float, nargs=3, default=(0.8, 0.04, 0.04))
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--vertical-smooth-lambda", type=float, default=0.02)
    parser.add_argument("--vertical-tvc-abs-lambda", type=float, default=0.0)
    parser.add_argument("--vertical-tvc-yaw-abs-lambda", type=float, default=0.0)
    parser.add_argument("--vertical-tvc-pitch-abs-lambda", type=float, default=0.0)
    parser.add_argument("--vertical-wy-abs-lambda", type=float, default=0.0)
    parser.add_argument("--vertical-tilt-weight", type=float, default=420.0)
    parser.add_argument("--vertical-angular-rate-weight", type=float, default=80.0)
    parser.add_argument("--vertical-gamma-roll-weight", type=float, default=520.0)
    parser.add_argument("--vertical-height-weight", type=float, default=1200.0)
    parser.add_argument("--vertical-velocity-weight", type=float, default=2600.0)
    parser.add_argument("--residual-gain-thrust", type=float, default=0.90)
    parser.add_argument("--residual-gain-yaw", type=float, default=1.00)
    parser.add_argument("--residual-gain-pitch", type=float, default=1.00)
    parser.add_argument("--residual-deadband", type=float, default=0.01)
    parser.add_argument("--vertical-tvc-limit-deg", type=float, default=None)
    parser.add_argument("--vertical-terminal-tvc-limit-deg", type=float, default=None)
    parser.add_argument("--vertical-terminal-tvc-limit-start-y", type=float, default=None)
    parser.add_argument("--vertical-terminal-tvc-limit-end-y", type=float, default=None)
    parser.add_argument("--vertical-tvc-centering-start-y", type=float, default=None)
    parser.add_argument("--vertical-tvc-centering-end-y", type=float, default=None)
    parser.add_argument("--vertical-tvc-centering-min-gain", type=float, default=None)
    parser.add_argument("--vertical-tvc-centering-power", type=float, default=None)
    parser.add_argument("--vertical-guidance-zero-tvc", action="store_true")
    parser.add_argument("--vertical-guidance-tvc-blend", type=float, default=None)
    parser.add_argument("--guidance-blend-initial", type=float, default=1.0)
    parser.add_argument("--guidance-blend-final", type=float, default=1.0)
    parser.add_argument("--policy-total-mix-initial", type=float, default=0.0)
    parser.add_argument("--policy-total-mix-final", type=float, default=0.0)
    parser.add_argument("--vertical-no-inherit-initial-action", action="store_true")
    parser.add_argument("--vertical-no-force-initial-action-first-step", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=231000)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    train_metrics = train_vertical(
        round_index=args.round_index,
        k_damp=args.k_damp,
        total_timesteps=args.total_timesteps,
        seed=args.seed,
        init_model_path=args.init_model_path,
        init_action_bias=tuple(args.init_action_bias) if args.init_action_bias is not None else None,
        policy_action_scale=tuple(args.policy_action_scale),
        learning_rate=args.learning_rate,
        vertical_smooth_lambda=args.vertical_smooth_lambda,
        vertical_tvc_abs_lambda=args.vertical_tvc_abs_lambda,
        vertical_tvc_yaw_abs_lambda=args.vertical_tvc_yaw_abs_lambda,
        vertical_tvc_pitch_abs_lambda=args.vertical_tvc_pitch_abs_lambda,
        vertical_wy_abs_lambda=args.vertical_wy_abs_lambda,
        vertical_tilt_weight=args.vertical_tilt_weight,
        vertical_angular_rate_weight=args.vertical_angular_rate_weight,
        vertical_gamma_roll_weight=args.vertical_gamma_roll_weight,
        vertical_height_weight=args.vertical_height_weight,
        vertical_velocity_weight=args.vertical_velocity_weight,
        residual_gain_thrust=args.residual_gain_thrust,
        residual_gain_yaw=args.residual_gain_yaw,
        residual_gain_pitch=args.residual_gain_pitch,
        residual_deadband=args.residual_deadband,
        vertical_tvc_limit_deg=args.vertical_tvc_limit_deg,
        vertical_terminal_tvc_limit_deg=args.vertical_terminal_tvc_limit_deg,
        vertical_terminal_tvc_limit_start_y=args.vertical_terminal_tvc_limit_start_y,
        vertical_terminal_tvc_limit_end_y=args.vertical_terminal_tvc_limit_end_y,
        vertical_tvc_centering_start_y=args.vertical_tvc_centering_start_y,
        vertical_tvc_centering_end_y=args.vertical_tvc_centering_end_y,
        vertical_tvc_centering_min_gain=args.vertical_tvc_centering_min_gain,
        vertical_tvc_centering_power=args.vertical_tvc_centering_power,
        vertical_guidance_zero_tvc=args.vertical_guidance_zero_tvc,
        vertical_guidance_tvc_blend=args.vertical_guidance_tvc_blend,
        guidance_blend_initial=args.guidance_blend_initial,
        guidance_blend_final=args.guidance_blend_final,
        policy_total_mix_initial=args.policy_total_mix_initial,
        policy_total_mix_final=args.policy_total_mix_final,
        vertical_inherit_initial_action=(not bool(args.vertical_no_inherit_initial_action)),
        vertical_force_initial_action_on_first_step=(not bool(args.vertical_no_force_initial_action_first_step)),
    )
    print(json.dumps(train_metrics, ensure_ascii=False, indent=2))
    if not args.skip_eval:
        eval_summary = evaluate_vertical_model(
            model_path=Path(train_metrics["model_path"]),
            env_config_path=Path(train_metrics["env_config_path"]),
            reward_config_path=Path(train_metrics["reward_config_path"]),
            round_index=args.round_index,
            k_damp=args.k_damp,
            episodes=args.eval_episodes,
            seed=args.eval_seed,
            eval_tag=f"vertical{args.round_index}test",
        )
        print(json.dumps(eval_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
