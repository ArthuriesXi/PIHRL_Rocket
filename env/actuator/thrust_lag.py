# 本文件用于实现推力一阶滞后动态。

"""Thrust lag model."""

from __future__ import annotations


def thrust_first_order(current: float, target: float, dt: float, tau: float) -> float:
    """Apply first-order lag for thrust command."""
    if tau <= 1e-9:
        return float(target)
    alpha = float(dt) / (float(tau) + float(dt))
    return float(current + alpha * (target - current))
