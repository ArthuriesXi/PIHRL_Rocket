# 本文件用于实现动作平滑性惩罚计算。

"""Smoothness penalty for action changes."""

from __future__ import annotations

import numpy as np


def smoothness_penalty(u_actual: np.ndarray, u_prev: np.ndarray, lambda_smooth: float) -> float:
    """Compute smoothness penalty term."""
    diff = np.asarray(u_actual, dtype=np.float64) - np.asarray(u_prev, dtype=np.float64)
    return -float(lambda_smooth) * float(np.dot(diff, diff))


def smoothness_penalty_weighted(
    u_actual: np.ndarray,
    u_prev: np.ndarray,
    lambda_thrust: float,
    lambda_tvc: float,
) -> float:
    """Channel-weighted smoothness penalty."""
    diff = np.asarray(u_actual, dtype=np.float64) - np.asarray(u_prev, dtype=np.float64)
    thrust_term = float(lambda_thrust) * float(diff[0] * diff[0])
    tvc_term = float(lambda_tvc) * float(diff[1] * diff[1] + diff[2] * diff[2])
    return -(thrust_term + tvc_term)


def tvc_jerk_penalty(
    u_actual: np.ndarray,
    u_prev: np.ndarray,
    u_prev2: np.ndarray,
    lambda_tvc_jerk: float,
) -> float:
    """Penalize TVC action jerk to suppress high-frequency gimbal chatter."""
    curr_diff = np.asarray(u_actual, dtype=np.float64) - np.asarray(u_prev, dtype=np.float64)
    prev_diff = np.asarray(u_prev, dtype=np.float64) - np.asarray(u_prev2, dtype=np.float64)
    jerk_tvc = curr_diff[1:3] - prev_diff[1:3]
    return -float(lambda_tvc_jerk) * float(np.dot(jerk_tvc, jerk_tvc))


def tvc_sign_switch_penalty(
    u_actual: np.ndarray,
    u_prev: np.ndarray,
    lambda_tvc_switch: float,
    deadzone: float = 0.03,
    channel_weights: tuple[float, float] = (1.0, 1.0),
) -> float:
    """Penalize yaw/pitch sign flips to suppress oscillatory gimbal switching."""
    lam = float(lambda_tvc_switch)
    if lam <= 0.0:
        return 0.0

    ua = np.asarray(u_actual, dtype=np.float64)
    up = np.asarray(u_prev, dtype=np.float64)
    dz = float(max(0.0, deadzone))

    penalty = 0.0
    weights = np.asarray(channel_weights, dtype=np.float64).reshape(2)
    for offset, idx in enumerate((1, 2)):
        a_prev = float(up[idx])
        a_curr = float(ua[idx])
        if abs(a_prev) <= dz or abs(a_curr) <= dz:
            continue
        if a_prev * a_curr < 0.0:
            # Magnitude-aware penalty: stronger punishment for large sign flips.
            penalty += lam * float(weights[offset]) * 0.5 * (abs(a_prev) + abs(a_curr))
    return -float(penalty)


def tvc_rate_penalty(
    u_actual: np.ndarray,
    u_prev: np.ndarray,
    lambda_tvc_rate: float,
    dt_s: float,
    soft_rate_norm_per_s: float,
    power: float = 2.0,
) -> float:
    """Penalize excessive TVC rate relative to a soft threshold."""
    lam = float(lambda_tvc_rate)
    if lam <= 0.0:
        return 0.0
    dt = max(float(dt_s), 1.0e-6)
    soft = max(float(soft_rate_norm_per_s), 1.0e-6)
    p = max(float(power), 1.0)
    ua = np.asarray(u_actual, dtype=np.float64)
    up = np.asarray(u_prev, dtype=np.float64)
    rate = np.abs((ua[1:3] - up[1:3]) / dt)
    excess = np.maximum(rate - soft, 0.0) / soft
    return -lam * float(np.sum(excess**p))


def throttle_rate_penalty(
    u_actual: np.ndarray,
    u_prev: np.ndarray,
    lambda_throttle_rate: float,
    dt_s: float,
    soft_rate_norm_per_s: float,
    power: float = 2.0,
) -> float:
    """Penalize excessive throttle rate relative to a soft threshold."""
    lam = float(lambda_throttle_rate)
    if lam <= 0.0:
        return 0.0
    dt = max(float(dt_s), 1.0e-6)
    soft = max(float(soft_rate_norm_per_s), 1.0e-6)
    p = max(float(power), 1.0)
    ua = np.asarray(u_actual, dtype=np.float64)
    up = np.asarray(u_prev, dtype=np.float64)
    rate = abs(float(ua[0] - up[0])) / dt
    excess = max(rate - soft, 0.0) / soft
    return -lam * float(excess**p)


def tvc_jitter_penalty(
    u_actual: np.ndarray,
    u_prev: np.ndarray,
    u_prev2: np.ndarray,
    lambda_tvc_jitter: float,
    dt_s: float,
    soft_jitter_norm_per_s2: float,
    power: float = 2.0,
) -> float:
    """Penalize high-frequency TVC jitter measured by rate-jerk."""
    lam = float(lambda_tvc_jitter)
    if lam <= 0.0:
        return 0.0
    dt = max(float(dt_s), 1.0e-6)
    soft = max(float(soft_jitter_norm_per_s2), 1.0e-6)
    p = max(float(power), 1.0)
    ua = np.asarray(u_actual, dtype=np.float64)
    up = np.asarray(u_prev, dtype=np.float64)
    up2 = np.asarray(u_prev2, dtype=np.float64)
    rate_curr = (ua[1:3] - up[1:3]) / dt
    rate_prev = (up[1:3] - up2[1:3]) / dt
    jitter = np.abs((rate_curr - rate_prev) / dt)
    excess = np.maximum(jitter - soft, 0.0) / soft
    return -lam * float(np.sum(excess**p))
