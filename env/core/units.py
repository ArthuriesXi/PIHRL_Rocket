# 本文件用于定义角度弧度转换等基础单位工具。

"""Unit conversion helpers."""

from __future__ import annotations

import numpy as np


DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi


def deg_to_rad(value: float) -> float:
    """Convert degree to radian."""
    return float(value) * DEG2RAD


def rad_to_deg(value: float) -> float:
    """Convert radian to degree."""
    return float(value) * RAD2DEG
