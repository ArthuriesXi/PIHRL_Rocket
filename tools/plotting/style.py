# 本文件用于定义绘图风格参数。

"""Matplotlib style helpers."""

from __future__ import annotations

import matplotlib.pyplot as plt


def apply_default_style() -> None:
    """Apply simple plotting style."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False
