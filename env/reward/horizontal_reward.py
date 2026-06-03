# 本文件用于实现 horizontal 阶段奖励计算。

"""Horizontal reward computation."""

from __future__ import annotations

import numpy as np

from env.reward.error_metric import _reward_cfg, build_error_vector, compute_phi
from env.reward.smoothness import (
    smoothness_penalty,
    smoothness_penalty_weighted,
    tvc_jerk_penalty,
    tvc_sign_switch_penalty,
)
from env.reward.terminal_bonus import terminal_reward


def compute_horizontal_reward(
    position: np.ndarray,
    velocity: np.ndarray,
    quaternion: np.ndarray,
    euler_deg: np.ndarray,
    omega: np.ndarray,
    alpha_deg: float,
    beta_deg: float,
    target_position: np.ndarray,
    target_velocity: np.ndarray,
    prev_phi: float,
    u_actual: np.ndarray,
    u_prev: np.ndarray,
    u_prev2: np.ndarray,
    success: bool,
    done: bool,
    failure: bool,
) -> tuple[float, float]:
    """Return total reward and current Phi for horizontal stage."""
    cfg = _reward_cfg()
    e = build_error_vector(
        position,
        velocity,
        euler_deg,
        omega,
        alpha_deg,
        beta_deg,
        target_position,
        target_velocity,
        quaternion=quaternion,
        stage="horizontal",
    )
    phi = compute_phi(e, stage="horizontal")

    progress_cfg = cfg["reward_terms"]["progress"]
    window_cfg = cfg["reward_terms"]["target_window"]
    smooth_cfg = cfg["reward_terms"]["smoothness"]
    term_cfg = cfg["reward_terms"]["terminal"]
    safety_cfg = cfg["reward_terms"].get("safety", {})

    progress_scale = float(progress_cfg.get("scale", 1.0))
    window_scale = float(window_cfg.get("scale_horizontal", window_cfg.get("scale", 1.0)))
    smooth_scale = float(smooth_cfg.get("scale", 1.0))
    terminal_scale = float(term_cfg.get("scale", 1.0))

    r_progress = float(np.clip(prev_phi - phi, -1.0, 1.0))
    window = np.array([5.0, 10.0, 1.5, 10.0, 5.0, 0.5, 10.0, 10.0], dtype=np.float64)
    r_window = float(np.sum((np.abs(e) <= window).astype(np.float64)))
    if "horizontal_lambda_thrust" in smooth_cfg or "horizontal_lambda_tvc" in smooth_cfg:
        lambda_thrust = float(smooth_cfg.get("horizontal_lambda_thrust", smooth_cfg.get("horizontal_lambda", 0.05)))
        lambda_tvc = float(smooth_cfg.get("horizontal_lambda_tvc", smooth_cfg.get("horizontal_lambda", 0.05)))
        r_smooth = smoothness_penalty_weighted(u_actual, u_prev, lambda_thrust, lambda_tvc)
    else:
        r_smooth = smoothness_penalty(u_actual, u_prev, smooth_cfg["horizontal_lambda"])

    lambda_tvc_jerk = float(smooth_cfg.get("horizontal_lambda_tvc_jerk", 0.0))
    if lambda_tvc_jerk > 0.0:
        r_smooth += tvc_jerk_penalty(u_actual, u_prev, u_prev2, lambda_tvc_jerk)

    lambda_tvc_switch = float(smooth_cfg.get("horizontal_lambda_tvc_switch", 0.0))
    tvc_switch_deadzone = float(smooth_cfg.get("horizontal_tvc_switch_deadzone", 0.03))
    if lambda_tvc_switch > 0.0:
        switch_yaw_weight = float(smooth_cfg.get("horizontal_tvc_switch_yaw_weight", 1.0))
        switch_pitch_weight = float(smooth_cfg.get("horizontal_tvc_switch_pitch_weight", 1.0))
        r_smooth += tvc_sign_switch_penalty(
            u_actual=u_actual,
            u_prev=u_prev,
            lambda_tvc_switch=lambda_tvc_switch,
            deadzone=tvc_switch_deadzone,
            channel_weights=(switch_yaw_weight, switch_pitch_weight),
        )

    # Roll-angle barrier: sharply penalize nearing the hard roll limit.
    lambda_roll_barrier = float(safety_cfg.get("horizontal_lambda_roll_barrier", 0.0))
    r_roll_barrier = 0.0
    if lambda_roll_barrier > 0.0:
        roll_limit_deg = max(float(safety_cfg.get("roll_barrier_limit_deg", 10.0)), 1.0e-6)
        start_ratio = float(safety_cfg.get("roll_barrier_start_ratio", 0.6))
        start_ratio = float(np.clip(start_ratio, 0.0, 0.99))
        gamma_abs = float(abs(np.asarray(euler_deg, dtype=np.float64)[2]))
        ratio = gamma_abs / roll_limit_deg
        if ratio > start_ratio:
            norm = (ratio - start_ratio) / max(1.0 - start_ratio, 1.0e-6)
            r_roll_barrier = -lambda_roll_barrier * float(norm * norm)

    r_term = terminal_reward(success, done, failure, phi, term_cfg["R_success"], term_cfg["R_fail"], term_cfg["lambda_terminal"])

    total = progress_scale * r_progress + window_scale * r_window + smooth_scale * r_smooth + terminal_scale * r_term + r_roll_barrier
    return float(total), float(phi)
