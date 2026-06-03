# 本文件用于实现 stage1/stage0 成功窗口判定。

"""Success condition checks."""

from __future__ import annotations

import numpy as np

from env.core.state import RocketState


def _in_range(value: float, lo: float, hi: float) -> bool:
    return float(lo) <= float(value) <= float(hi)


def horizontal_success(state: RocketState, euler_deg: np.ndarray, window: dict) -> bool:
    """Check horizontal handoff window success."""
    theta = float(euler_deg[1])
    gamma = float(euler_deg[2])
    return all(
        [
            _in_range(state.position[0], *window["x"]),
            _in_range(state.position[2], *window["z"]),
            _in_range(state.velocity[0], *window["vx"]),
            _in_range(state.velocity[2], *window["vz"]),
            _in_range(theta, *window["theta_deg"]),
            abs(gamma) <= float(window["gamma_abs_deg_max"]),
            _in_range(state.position[1], *window["y"]),
            _in_range(state.velocity[1], *window["vy"]),
        ]
    )


def vertical_success(state: RocketState, euler_deg: np.ndarray, window: dict) -> bool:
    """Check vertical terminal window success."""
    theta = float(euler_deg[1])
    gamma = float(euler_deg[2])
    return all(
        [
            _in_range(state.position[1], *window["y"]),
            _in_range(state.velocity[1], *window["vy"]),
            _in_range(state.position[0], *window["x"]),
            _in_range(state.position[2], *window["z"]),
            _in_range(state.velocity[0], *window["vx"]),
            _in_range(state.velocity[2], *window["vz"]),
            _in_range(theta, *window["theta_deg"]),
            abs(gamma) <= float(window["gamma_abs_deg_max"]),
        ]
    )
