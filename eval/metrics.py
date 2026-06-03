# 本文件用于计算评估指标。

"""Evaluation metrics computation."""

from __future__ import annotations

import numpy as np


def compute_success_rate(results: list[dict]) -> float:
    """Compute success rate from rollout results."""
    if not results:
        return 0.0
    return float(np.mean([1.0 if r.get("success", False) else 0.0 for r in results]))


def terminal_position_error(terminal_state: np.ndarray, target: np.ndarray) -> float:
    """Compute terminal position L2 error."""
    return float(np.linalg.norm(np.asarray(terminal_state[0:3]) - np.asarray(target[0:3])))


def terminal_velocity_error(terminal_state: np.ndarray, target_velocity: np.ndarray) -> float:
    """Compute terminal velocity L2 error."""
    return float(np.linalg.norm(np.asarray(terminal_state[3:6]) - np.asarray(target_velocity)))


def terminal_attitude_error(terminal_euler_deg: np.ndarray, target_theta_deg: float = -90.0) -> float:
    """Compute simple attitude deviation metric."""
    return float(np.linalg.norm([terminal_euler_deg[1] - target_theta_deg, terminal_euler_deg[2]]))


def terminal_angular_rate(terminal_state: np.ndarray) -> float:
    """Compute omega norm at terminal."""
    return float(np.linalg.norm(np.asarray(terminal_state[10:13])))


def fuel_consumption(initial_mass: float, terminal_mass: float) -> float:
    """Compute fuel usage."""
    return float(max(initial_mass - terminal_mass, 0.0))


def collect_metrics(
    success_rate: float,
    pos_err: float,
    vel_err: float,
    att_err: float,
    omega_norm: float,
    fuel_used: float,
    k_damp: float,
) -> dict:
    """Pack metrics dict."""
    return {
        "success_rate": float(success_rate),
        "terminal_position_error": float(pos_err),
        "terminal_velocity_error": float(vel_err),
        "terminal_attitude_error": float(att_err),
        "terminal_angular_rate": float(omega_norm),
        "fuel_consumption": float(fuel_used),
        "k_damp": float(k_damp),
    }
