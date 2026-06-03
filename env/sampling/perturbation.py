# 本文件用于实现初始状态或参数的随机扰动工具。

"""Perturbation helpers."""

from __future__ import annotations

import numpy as np


def add_gaussian_noise(value: np.ndarray, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Add Gaussian noise to vector."""
    generator = rng or np.random.default_rng()
    return np.asarray(value, dtype=np.float64) + generator.normal(0.0, float(sigma), size=np.asarray(value).shape)
