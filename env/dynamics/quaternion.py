# 本文件用于实现四元数归一化、姿态矩阵与欧拉角互转。

"""Quaternion utilities with w-first convention."""

from __future__ import annotations

import numpy as np


_EPS = 1e-12


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion and keep w-first order."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < _EPS:
        raise ValueError("Quaternion norm is too small to normalize.")
    return q / n


def _quat_to_dcm_inertial_to_body_raw(q: np.ndarray) -> np.ndarray:
    """Internal helper: inertial-to-body DCM from w-first quaternion."""
    q0, q1, q2, q3 = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (q2**2 + q3**2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1**2 + q3**2), 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1**2 + q2**2)],
        ],
        dtype=np.float64,
    )


def quat_to_dcm_body_to_inertial(q: np.ndarray) -> np.ndarray:
    """Convert w-first quaternion to DCM from body to inertial."""
    return _quat_to_dcm_inertial_to_body_raw(q).T


def quat_to_dcm_inertial_to_body(q: np.ndarray) -> np.ndarray:
    """Convert w-first quaternion to DCM from inertial to body."""
    return _quat_to_dcm_inertial_to_body_raw(q)


def euler_to_quat(psi: float, theta: float, gamma: float) -> np.ndarray:
    """Convert project euler [psi_y, theta_z, gamma_x] to w-first quaternion."""
    ctheta = np.cos(theta * 0.5)
    stheta = np.sin(theta * 0.5)
    cpsi = np.cos(psi * 0.5)
    spsi = np.sin(psi * 0.5)
    cgamma = np.cos(gamma * 0.5)
    sgamma = np.sin(gamma * 0.5)

    # Standard ZYX extraction, but project variables are named:
    # yaw_z = theta, pitch_y = psi, roll_x = gamma.
    q0 = ctheta * cpsi * cgamma + stheta * spsi * sgamma
    q1 = ctheta * cpsi * sgamma - stheta * spsi * cgamma
    q2 = stheta * cpsi * sgamma + ctheta * spsi * cgamma
    q3 = stheta * cpsi * cgamma - ctheta * spsi * sgamma
    return quat_normalize(np.array([q0, q1, q2, q3], dtype=np.float64))


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert quaternion to project engineering attitude [psi, theta, gamma]."""
    q0, q1, q2, q3 = quat_normalize(q)

    siny_cosp = 2.0 * (q0 * q3 + q1 * q2)
    cosy_cosp = 1.0 - 2.0 * (q2 * q2 + q3 * q3)
    theta = np.arctan2(siny_cosp, cosy_cosp)

    # Use the body-x out-of-plane component for psi so near-vertical flight
    # does not trade yaw-like angle with roll-like angle in plots/constraints.
    sinp = 2.0 * (q0 * q2 + q1 * q3)
    psi = np.arcsin(np.clip(sinp, -1.0, 1.0))

    sinr_cosp = 2.0 * (q0 * q1 + q2 * q3)
    cosr_cosp = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
    gamma = np.arctan2(sinr_cosp, cosr_cosp)

    return np.array([psi, theta, gamma], dtype=np.float64)


def omega_matrix(omega: np.ndarray) -> np.ndarray:
    """Return Omega(omega) matrix for q_dot = 0.5 * Omega * q."""
    wx, wy, wz = np.asarray(omega, dtype=np.float64)
    return np.array(
        [
            [0.0, -wx, -wy, -wz],
            [wx, 0.0, wz, -wy],
            [wy, -wz, 0.0, wx],
            [wz, wy, -wx, 0.0],
        ],
        dtype=np.float64,
    )
