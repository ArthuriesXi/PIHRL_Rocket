# 本文件用于绘制 episode reward 曲线。

"""Reward curve plotting utility."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from tools.plotting.style import apply_default_style


def plot_reward(df_or_path, save_path: str | Path | None = None):
    """Plot episode reward curve."""
    apply_default_style()
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["episode"], df["reward"], label="episode reward")
    ax.set_xlabel("episode")
    ax.set_ylabel("reward")
    ax.legend()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
