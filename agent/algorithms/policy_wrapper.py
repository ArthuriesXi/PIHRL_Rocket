# 本文件用于提供策略调用包装接口。

"""Policy wrapper helper."""

from __future__ import annotations

import numpy as np


class PolicyWrapper:
    """Unified policy inference interface."""

    def __init__(self, model) -> None:
        self.model = model

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Predict action from observation."""
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return np.asarray(action, dtype=np.float64)
