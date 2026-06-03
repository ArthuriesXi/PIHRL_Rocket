# 本文件用于实现马赫数气动系数查表与气动力/气动力矩计算。

"""Aerodynamics model based on lookup table."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from env.core.constants import RocketConfig, load_yaml
from env.dynamics.quaternion import quat_to_dcm_body_to_inertial, quat_to_dcm_inertial_to_body


@dataclass
class AeroOutput:
    """Aerodynamic force/moment result."""

    force_body: np.ndarray
    force_inertial: np.ndarray
    moment_body: np.ndarray
    alpha: float
    beta: float
    mach: float
    dynamic_pressure: float


@lru_cache(maxsize=1)
def _aero_table() -> dict:
    return load_yaml("config/tables/table_06_aero_coeff.yaml")["aero_coeff"]


def _interp_coeff(ma: float) -> dict:
    table = _aero_table()
    cols = table["columns"]
    data = np.asarray(table["data"], dtype=np.float64)
    machs = data[:, 0]
    m = np.clip(float(ma), float(machs.min()), float(machs.max()))
    values = {}
    for idx, col in enumerate(cols[1:], start=1):
        values[col] = float(np.interp(m, machs, data[:, idx]))
    return values


def aerodynamic_force_moment(
    velocity_inertial: np.ndarray,
    quaternion: np.ndarray,
    omega_body: np.ndarray,
    wind_inertial: np.ndarray,
    rho: float,
    sound_speed: float,
    cfg: RocketConfig,
) -> AeroOutput:
    """Compute aerodynamic force and moment in body/inertial frames."""
    r_ib = quat_to_dcm_inertial_to_body(quaternion)
    r_bi = quat_to_dcm_body_to_inertial(quaternion)

    v_rel_inertial = np.asarray(velocity_inertial, dtype=np.float64) - np.asarray(wind_inertial, dtype=np.float64)
    v_body = r_ib @ v_rel_inertial
    v = float(np.linalg.norm(v_body))

    if v < 1e-6:
        zero = np.zeros(3, dtype=np.float64)
        return AeroOutput(zero, zero, zero, 0.0, 0.0, 0.0, 0.0)

    # Keep aerodynamic-angle convention aligned with rocketlanding_RL:
    # wind-axis is built from air-relative flow u = -v_body.
    ux, uy, uz = -np.asarray(v_body, dtype=np.float64)
    if abs(ux) > 1e-6 or abs(uy) > 1e-6:
        alpha = float(np.arctan2(-uy, ux))
    else:
        alpha = 0.0
    lateral_speed = float(np.hypot(ux, uy))
    if lateral_speed > 1e-6 or abs(uz) > 1e-6:
        beta = float(np.arctan2(uz, lateral_speed))
    else:
        beta = 0.0

    qbar = 0.5 * float(rho) * v * v
    ma = v / max(float(sound_speed), 1e-6)
    c = _interp_coeff(ma)

    f_wind = qbar * cfg.reference_area * np.array([c["Cx"], c["Cy_alpha"] * alpha, c["Cz_beta"] * beta], dtype=np.float64)
    cz, sz = np.cos(alpha), np.sin(alpha)
    cy, sy = np.cos(beta), np.sin(beta)
    rz = np.array([[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    f_body = rz @ ry @ f_wind
    f_inertial = r_bi @ f_body

    m_static = qbar * cfg.reference_area * cfg.reference_length * np.array(
        [0.0, c["my_beta"] * beta, c["mz_alpha"] * alpha],
        dtype=np.float64,
    )

    omega = np.asarray(omega_body, dtype=np.float64)
    m_damp = (
        qbar
        * cfg.reference_area
        * (cfg.reference_length**2)
        / max(v, 1e-6)
        * np.array([c["mx_wx"] * omega[0], c["my_wy"] * omega[1], c["mz_wz"] * omega[2]], dtype=np.float64)
    )

    m_body = m_static + m_damp
    return AeroOutput(f_body, f_inertial, m_body, alpha, beta, float(ma), float(qbar))
