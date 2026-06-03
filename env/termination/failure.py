# 本文件用于实现失败判据与失败原因输出。

"""Failure checks with reason strings."""

from __future__ import annotations

import numpy as np

from env.core.state import RocketState
from env.termination.constraints import quaternion_norm_ok, roll_angle_ok


def detect_failure(
    state: RocketState,
    euler_deg: np.ndarray,
    elapsed_time: float,
    max_time: float,
    dry_mass: float,
    max_abs_speed: float,
    max_abs_position: float,
    max_abs_angle_deg: float,
    stage: str | None = None,
    vertical_touchdown_y: float = 20.6,
    vertical_theta_window_deg: tuple[float, float] | None = None,
    vertical_theta_tolerance_deg: float = 0.1,
    vertical_theta_check_below_y: float | None = None,
) -> str | None:
    """Return failure reason string or None."""
    if not roll_angle_ok(float(euler_deg[2]), 10.0):
        return "roll_angle_limit"
    if stage == "vertical":
        if vertical_theta_window_deg is not None:
            check_theta = True
            if vertical_theta_check_below_y is not None:
                check_theta = float(state.position[1]) <= float(vertical_theta_check_below_y)
            if check_theta:
                theta = float(euler_deg[1])
                lo, hi = float(vertical_theta_window_deg[0]), float(vertical_theta_window_deg[1])
                tol = float(max(0.0, vertical_theta_tolerance_deg))
                if theta < (lo - tol) or theta > (hi + tol):
                    return "vertical_theta_window_violation"
        if float(state.position[1]) < float(vertical_touchdown_y):
            return "touchdown_floor_violation"
        if float(state.velocity[1]) > 0.0 and float(state.position[1]) > float(vertical_touchdown_y):
            return "vertical_reverse_flight"
    if not quaternion_norm_ok(state.quaternion, tol=0.05):
        return "quaternion_not_normalized"
    if state.mass < dry_mass - 1e-6:
        return "mass_below_dry_mass"
    if np.any(np.abs(euler_deg) > max_abs_angle_deg):
        return "attitude_limit"
    if np.linalg.norm(state.velocity) > max_abs_speed:
        return "speed_limit"
    if np.linalg.norm(state.position) > max_abs_position:
        return "position_limit"
    if elapsed_time >= max_time:
        return "timeout"
    return None
