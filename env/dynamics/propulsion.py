# 本文件用于计算推力矢量及其力矩。

"""Propulsion model and thrust vector mapping."""

from __future__ import annotations

import numpy as np

from env.core.constants import RocketConfig
from env.dynamics.quaternion import quat_to_dcm_body_to_inertial


def thrust_vector_body(thrust: float, delta_z: float, delta_y: float) -> np.ndarray:
    """Compute thrust vector in body frame: Rz(delta_z) * Ry(delta_y) * e_x."""
    cz, sz = np.cos(delta_z), np.sin(delta_z)
    cy, sy = np.cos(delta_y), np.sin(delta_y)

    # Keep the same sign convention as rocketlanding_RL / MATLAB reference.
    rz = np.array([[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return float(thrust) * (rz @ ry @ ex)


def thrust_force_and_moment(
    thrust: float,
    delta_z: float,
    delta_y: float,
    quaternion: np.ndarray,
    cfg: RocketConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return thrust body force, inertial force, and body moment."""
    f_body = thrust_vector_body(thrust, delta_z, delta_y)
    r_bi = quat_to_dcm_body_to_inertial(quaternion)
    f_inertial = r_bi @ f_body
    r_engine = np.array([-cfg.center_of_gravity, 0.0, 0.0], dtype=np.float64)
    m_body = np.cross(r_engine, f_body)
    return f_body, f_inertial, m_body


def mass_flow_rate(thrust_actual: float, isp: float, g0: float) -> float:
    """Compute m_dot = -T/(Isp*g0), with zero when thrust is zero."""
    if thrust_actual <= 0.0:
        return 0.0
    return -float(thrust_actual) / (float(isp) * float(g0))
