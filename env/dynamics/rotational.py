# 本文件用于实现转动动力学微分方程。

"""Rotational dynamics equations."""

from __future__ import annotations

import numpy as np

from env.dynamics.quaternion import omega_matrix


def rotational_derivatives(
    quaternion: np.ndarray,
    omega: np.ndarray,
    inertia: np.ndarray,
    moment_thrust_body: np.ndarray,
    moment_aero_body: np.ndarray,
    moment_damp_body: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dq/dt and domega/dt."""
    q_dot = 0.5 * omega_matrix(omega) @ np.asarray(quaternion, dtype=np.float64)
    i_omega = inertia @ np.asarray(omega, dtype=np.float64)
    rhs = (
        np.asarray(moment_thrust_body, dtype=np.float64)
        + np.asarray(moment_aero_body, dtype=np.float64)
        + np.asarray(moment_damp_body, dtype=np.float64)
        - np.cross(np.asarray(omega, dtype=np.float64), i_omega)
    )
    omega_dot = np.linalg.solve(inertia, rhs)
    return q_dot, omega_dot
