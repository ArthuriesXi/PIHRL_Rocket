# 本文件用于实现归一化动作到物理动作目标值的映射。

"""Normalized-to-physical actuator mapping."""

from __future__ import annotations

import numpy as np

from env.core.constants import RocketConfig


def map_u_to_target(
    u_cmd: np.ndarray,
    cfg: RocketConfig,
) -> tuple[float, float, float]:
    """Map normalized u_cmd to target thrust and TVC angles.

    Returns (thrust_target, delta_yaw, delta_pitch).
    """
    u = np.clip(np.asarray(u_cmd, dtype=np.float64), -1.0, 1.0)
    u_t, u_yaw, u_pitch = float(u[0]), float(u[1]), float(u[2])

    # No u_t-domain cutoff: map directly into [T_min, T_max].
    thrust_target = cfg.min_thrust + ((u_t + 1.0) / 2.0) * (cfg.max_thrust - cfg.min_thrust)
    thrust_target = float(np.clip(thrust_target, cfg.min_thrust, cfg.max_thrust))

    delta_max = np.deg2rad(cfg.max_tvc_angle_deg)
    delta_yaw = float(np.clip(u_yaw, -1.0, 1.0) * delta_max)
    delta_pitch = float(np.clip(u_pitch, -1.0, 1.0) * delta_max)
    return thrust_target, delta_yaw, delta_pitch
