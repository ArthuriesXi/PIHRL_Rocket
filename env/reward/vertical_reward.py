# 本文件用于实现 vertical 阶段奖励计算。

"""Vertical reward computation."""

from __future__ import annotations

import numpy as np

from env.reward.error_metric import _reward_cfg, build_error_vector, compute_phi
from env.reward.smoothness import smoothness_penalty
from env.reward.terminal_bonus import terminal_reward


def compute_vertical_reward(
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
    success: bool,
    done: bool,
    failure: bool,
) -> tuple[float, float]:
    """Return total reward and current Phi for vertical stage."""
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
        stage="vertical",
    )
    phi = compute_phi(e, stage="vertical")

    progress_cfg = cfg["reward_terms"]["progress"]
    window_cfg = cfg["reward_terms"]["target_window"]
    smooth_cfg = cfg["reward_terms"]["smoothness"]
    term_cfg = cfg["reward_terms"]["terminal"]

    progress_scale = float(progress_cfg.get("scale", 1.0))
    window_scale = float(window_cfg.get("scale_vertical", window_cfg.get("scale", 1.0)))
    smooth_scale = float(smooth_cfg.get("scale", 1.0))
    terminal_scale = float(term_cfg.get("scale", 1.0))

    r_progress = float(np.clip(prev_phi - phi, -1.0, 1.0))
    window = np.array([5.0, 1.0, 1.5, 0.5, 5.0, 0.5, 10.0, 10.0], dtype=np.float64)
    r_window = float(np.sum((np.abs(e) <= window).astype(np.float64)))
    r_smooth = smoothness_penalty(u_actual, u_prev, smooth_cfg["vertical_lambda"])
    # Optional control-effort term to directly suppress large TVC deflections.
    # This keeps PI-HRL structure unchanged while shaping residual behavior.
    lambda_tvc_abs = float(smooth_cfg.get("vertical_lambda_tvc_abs", 0.0))
    if lambda_tvc_abs > 0.0:
        r_smooth += -lambda_tvc_abs * float(u_actual[1] * u_actual[1] + u_actual[2] * u_actual[2])
    # Optional axis-wise TVC effort penalties. When provided, they are added
    # on top of the shared abs penalty to allow stronger pitch suppression.
    lambda_tvc_yaw_abs = float(smooth_cfg.get("vertical_lambda_tvc_yaw_abs", 0.0))
    if lambda_tvc_yaw_abs > 0.0:
        r_smooth += -lambda_tvc_yaw_abs * float(u_actual[1] * u_actual[1])
    lambda_tvc_pitch_abs = float(smooth_cfg.get("vertical_lambda_tvc_pitch_abs", 0.0))
    if lambda_tvc_pitch_abs > 0.0:
        r_smooth += -lambda_tvc_pitch_abs * float(u_actual[2] * u_actual[2])
    # Optional direct penalty on wy to further reduce terminal/body-y rate.
    lambda_wy_abs = float(smooth_cfg.get("vertical_lambda_wy_abs", 0.0))
    if lambda_wy_abs > 0.0:
        r_smooth += -lambda_wy_abs * float(omega[1] * omega[1])
    r_term = terminal_reward(success, done, failure, phi, term_cfg["R_success"], term_cfg["R_fail"], term_cfg["lambda_terminal"])

    total = progress_scale * r_progress + window_scale * r_window + smooth_scale * r_smooth + terminal_scale * r_term
    return float(total), float(phi)
