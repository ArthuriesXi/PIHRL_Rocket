# 本文件用于实现状态一阶欧拉积分器。

"""Numerical integration helpers."""

from __future__ import annotations

import numpy as np


def euler_step(value: np.ndarray, derivative: np.ndarray, dt: float) -> np.ndarray:
    """Perform one Euler integration step."""
    return np.asarray(value, dtype=np.float64) + np.asarray(derivative, dtype=np.float64) * float(dt)
