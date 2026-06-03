# 本文件用于实现 TVC 摆角的 EMA 平滑。

"""TVC EMA filter."""

from __future__ import annotations


def ema_filter(current: float, target: float, alpha: float) -> float:
    """Simple EMA update."""
    a = max(0.0, min(1.0, float(alpha)))
    return float((1.0 - a) * current + a * target)
