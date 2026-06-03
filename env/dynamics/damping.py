# 本文件用于计算姿态阻尼力矩项。

"""Attitude damping model."""

from __future__ import annotations

import numpy as np


def damping_moment(k_damp: float, inertia: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Compute M_damp = -k_damp * I * omega."""
    return -float(k_damp) * inertia @ np.asarray(omega, dtype=np.float64)
