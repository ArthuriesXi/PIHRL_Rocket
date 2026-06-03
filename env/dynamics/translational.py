# 本文件用于实现平动动力学微分方程。

"""Translational dynamics equations."""

from __future__ import annotations

import numpy as np


def translational_derivatives(
    velocity: np.ndarray,
    force_thrust_inertial: np.ndarray,
    force_aero_inertial: np.ndarray,
    mass: float,
    gravity: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dr/dt and dv/dt in inertial frame."""
    dr_dt = np.asarray(velocity, dtype=np.float64)
    fg = np.array([0.0, -float(mass) * float(gravity), 0.0], dtype=np.float64)
    dv_dt = (np.asarray(force_thrust_inertial, dtype=np.float64) + np.asarray(force_aero_inertial, dtype=np.float64) + fg) / float(mass)
    return dr_dt, dv_dt
