# 本文件用于实现执行机构幅值与变化率限制。

"""Actuator limiters."""

from __future__ import annotations

import numpy as np


def clip_scalar(value: float, min_value: float, max_value: float) -> float:
    """Clip scalar into [min_value, max_value]."""
    return float(np.clip(value, min_value, max_value))


def rate_limit_scalar(current: float, target: float, rate_limit: float, dt: float) -> float:
    """Apply scalar rate limit."""
    max_delta = abs(float(rate_limit) * float(dt))
    delta = float(target) - float(current)
    delta = float(np.clip(delta, -max_delta, max_delta))
    return float(current) + delta


def rate_limit_vector(current: np.ndarray, target: np.ndarray, rate_limit: float, dt: float) -> np.ndarray:
    """Apply shared element-wise rate limit on vector."""
    cur = np.asarray(current, dtype=np.float64)
    tar = np.asarray(target, dtype=np.float64)
    max_delta = abs(float(rate_limit) * float(dt))
    return cur + np.clip(tar - cur, -max_delta, max_delta)
