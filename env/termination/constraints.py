# 本文件用于实现姿态与边界约束检查函数。

"""Constraint checks for termination logic."""

from __future__ import annotations

import numpy as np


def roll_angle_ok(gamma_deg: float, limit_deg: float = 10.0) -> bool:
    """Check roll angle constraint |gamma| <= limit."""
    return abs(float(gamma_deg)) <= float(limit_deg)


def quaternion_norm_ok(q: np.ndarray, tol: float = 0.05) -> bool:
    """Check quaternion norm near one."""
    return abs(float(np.linalg.norm(q)) - 1.0) <= float(tol)
