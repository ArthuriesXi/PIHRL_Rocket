# 本文件用于实现横风向量生成函数。

"""Wind sampling helpers."""

from __future__ import annotations

import numpy as np


def wind_vector(speed: float, direction_deg: float) -> np.ndarray:
    """Generate wind inertial vector [wx, 0, wz]."""
    rad = np.deg2rad(float(direction_deg))
    return float(speed) * np.array([np.cos(rad), 0.0, np.sin(rad)], dtype=np.float64)
