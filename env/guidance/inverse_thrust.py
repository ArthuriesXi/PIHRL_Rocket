# 本文件用于实现由期望推力方向反解 TVC 与归一化动作。

"""Inverse mapping from desired thrust vector to normalized base action."""

from __future__ import annotations

import numpy as np

from env.core.constants import RocketConfig


def solve_base_action_from_desired_force(
    desired_force_body: np.ndarray,
    cfg: RocketConfig,
) -> np.ndarray:
    """Solve [u_T, u_yaw, u_pitch] from desired thrust vector in body frame."""
    f = np.asarray(desired_force_body, dtype=np.float64)
    t_des = float(np.linalg.norm(f))
    if t_des <= 1e-9:
        return np.array([-1.0, 0.0, 0.0], dtype=np.float64)

    n = f / t_des
    delta_max = np.deg2rad(cfg.max_tvc_angle_deg)
    ty = float(np.clip(n[1], -1.0, 1.0))
    tz = float(np.clip(n[2], -1.0, 1.0))

    # Inverse mapping aligned with rocketlanding_RL:
    # d = Rz(delta_z) * Ry(delta_y) * e_x
    delta_z = -float(np.arcsin(ty))
    cos_delta_z = max(float(np.cos(delta_z)), 1e-6)
    delta_y = float(np.arcsin(np.clip(tz / cos_delta_z, -1.0, 1.0)))

    delta_y = float(np.clip(delta_y, -delta_max, delta_max))
    delta_z = float(np.clip(delta_z, -delta_max, delta_max))

    t_des = float(np.clip(t_des, 0.0, cfg.max_thrust))
    if t_des <= 0.0:
        u_t = -1.0
    else:
        u_t = 2.0 * (t_des - cfg.min_thrust) / (cfg.max_thrust - cfg.min_thrust) - 1.0

    u_yaw = delta_z / delta_max
    u_pitch = delta_y / delta_max
    return np.clip(np.array([u_t, u_yaw, u_pitch], dtype=np.float64), -1.0, 1.0)
