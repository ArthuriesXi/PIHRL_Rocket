# 本文件用于构造综合误差指标 Phi 及其误差向量。

"""Error metric construction."""

from __future__ import annotations

import os
import numpy as np

from env.core.constants import load_yaml
from env.dynamics.quaternion import quat_to_dcm_body_to_inertial


REWARD_CFG_ENV_KEY = "PIHRL_REWARD_WEIGHTS_PATH"
DEFAULT_REWARD_CFG_PATH = "config/tables/table_08_reward_weights.yaml"


def _reward_cfg() -> dict:
    cfg_path = os.environ.get(REWARD_CFG_ENV_KEY, "").strip() or DEFAULT_REWARD_CFG_PATH
    return load_yaml(cfg_path)["reward_weights"]


def build_error_vector(
    position: np.ndarray,
    velocity: np.ndarray,
    euler_deg: np.ndarray,
    omega: np.ndarray,
    alpha_deg: float,
    beta_deg: float,
    target_position: np.ndarray,
    target_velocity: np.ndarray,
    target_theta_deg: float = -90.0,
    quaternion: np.ndarray | None = None,
    stage: str = "horizontal",
) -> np.ndarray:
    """Build 8-dim error vector e."""
    pos = np.asarray(position, dtype=np.float64)
    vel = np.asarray(velocity, dtype=np.float64)
    eul = np.asarray(euler_deg, dtype=np.float64)
    omg = np.asarray(omega, dtype=np.float64)

    lateral_pos_error = float(np.linalg.norm([pos[0] - target_position[0], pos[2] - target_position[2]]))
    vertical_height_error = float(pos[1] - target_position[1])
    lateral_vel_error = float(np.linalg.norm([vel[0] - target_velocity[0], vel[2] - target_velocity[2]]))
    vertical_vel_error = float(vel[1] - target_velocity[1])
    if quaternion is not None:
        q = np.asarray(quaternion, dtype=np.float64)
        r_bi = quat_to_dcm_body_to_inertial(q)
        body_x_inertial = r_bi @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        cos_tilt = float(np.clip(np.dot(body_x_inertial, np.array([0.0, 1.0, 0.0], dtype=np.float64)), -1.0, 1.0))
        tilt_from_quat = float(np.rad2deg(np.arccos(cos_tilt)))
        theta_error = abs(float(eul[1] - target_theta_deg))
        if stage == "vertical":
            # Vertical stage follows a strict pitch window; use direct theta error
            # as lower-bound to prevent "tilt-small but theta-off-window" cases.
            tilt_angle_error = float(max(tilt_from_quat, theta_error))
        else:
            tilt_angle_error = tilt_from_quat
    else:
        # Backward-compatible fallback when quaternion is not provided.
        tilt_angle_error = float(np.linalg.norm([eul[1] - target_theta_deg, eul[2]]))
    cfg = _reward_cfg()
    phi_shaping = cfg.get("phi_shaping", {})
    stage_cfg = phi_shaping.get(stage, {})

    omega_norm = float(np.linalg.norm(omg))
    omega_soft_deg_s = float(max(stage_cfg.get("omega_soft_deg_s", 1.0e9), 1.0e-6))
    omega_soft_rad_s = float(np.deg2rad(omega_soft_deg_s))
    omega_excess_gain = float(max(stage_cfg.get("omega_excess_gain", 0.0), 0.0))
    omega_excess = max(0.0, omega_norm - omega_soft_rad_s)
    angular_rate_error = float(omega_norm + omega_excess_gain * omega_excess)

    gamma_raw = float(eul[2])
    gamma_abs = abs(gamma_raw)
    gamma_soft_deg = float(max(stage_cfg.get("gamma_soft_deg", 1.0e9), 1.0e-6))
    gamma_excess_gain = float(max(stage_cfg.get("gamma_excess_gain", 0.0), 0.0))
    gamma_excess = max(0.0, gamma_abs - gamma_soft_deg)
    gamma_error = float(np.sign(gamma_raw) * (gamma_abs + gamma_excess_gain * gamma_excess))

    tilt_soft_deg = float(max(stage_cfg.get("tilt_soft_deg", 1.0e9), 1.0e-6))
    tilt_excess_gain = float(max(stage_cfg.get("tilt_excess_gain", 0.0), 0.0))
    tilt_excess = max(0.0, abs(tilt_angle_error) - tilt_soft_deg)
    tilt_angle_error = float(tilt_angle_error + tilt_excess_gain * tilt_excess)

    alpha_error = float(alpha_deg)

    return np.array(
        [
            lateral_pos_error,
            vertical_height_error,
            lateral_vel_error,
            vertical_vel_error,
            tilt_angle_error,
            angular_rate_error,
            alpha_error,
            gamma_error,
        ],
        dtype=np.float64,
    )


def get_scales() -> np.ndarray:
    """Load error normalization scales."""
    scales = _reward_cfg()["scales"]
    return np.array(
        [
            scales["lateral_position"],
            scales["vertical_height"],
            scales["lateral_velocity"],
            scales["vertical_velocity"],
            scales["tilt_angle_deg"],
            scales["angular_rate"],
            scales["angle_of_attack_deg"],
            scales["sideslip_angle_deg"],
        ],
        dtype=np.float64,
    )


def get_weight_vector(stage: str) -> np.ndarray:
    """Load weight vector for horizontal or vertical stage."""
    cfg = _reward_cfg()
    key = "horizontal_weights" if stage == "horizontal" else "vertical_weights"
    w = cfg[key]
    return np.array(
        [
            w["lateral_position"],
            w["vertical_height"],
            w["lateral_velocity"],
            w["vertical_velocity"],
            w["tilt_angle"],
            w["angular_rate"],
            w["angle_of_attack"],
            # If gamma_roll is present, use it explicitly; fallback keeps compatibility.
            w.get("gamma_roll", w["sideslip_angle"]),
        ],
        dtype=np.float64,
    )


def compute_phi(error_vector: np.ndarray, stage: str) -> float:
    """Compute Phi = e_bar^T W e_bar."""
    e = np.asarray(error_vector, dtype=np.float64)
    scales = get_scales()
    w = get_weight_vector(stage)
    e_bar = e / scales
    return float(np.sum(w * (e_bar**2)))
