# 本文件用于根据质量计算圆柱体近似惯量矩阵。

"""Mass and inertia model."""

from __future__ import annotations

import numpy as np

from env.core.constants import RocketConfig


def inertia_matrix(mass: float, cfg: RocketConfig) -> np.ndarray:
    """Compute cylindrical inertia matrix with body x-axis as longitudinal axis."""
    r = cfg.radius
    h = cfg.height
    ix = mass * r * r / 2.0
    iy = mass * (3.0 * r * r + h * h) / 12.0
    iz = iy
    return np.diag([ix, iy, iz]).astype(np.float64)
