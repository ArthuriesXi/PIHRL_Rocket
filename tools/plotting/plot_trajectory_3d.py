# 本文件用于绘制三维轨迹并设置 1:1 坐标比例。

"""3D trajectory plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tools.plotting.style import apply_default_style
from tools.plotting.trajectory_trim import trim_for_plot


def _phase_segments(df: pd.DataFrame, *, break_on_phase: bool = False) -> list[tuple[int, int]]:
    if (not bool(break_on_phase)) or "phase" not in df.columns or len(df) == 0:
        return [(0, len(df))]
    phase = df["phase"].fillna("").astype(str).to_numpy()
    if len(set(phase.tolist())) <= 1:
        return [(0, len(df))]
    cuts = np.where(phase[1:] != phase[:-1])[0] + 1
    bounds = [0] + [int(v) for v in cuts] + [len(df)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]


def _plot_3d_segments(
    ax,
    df: pd.DataFrame,
    *,
    color: str,
    linewidth: float,
    linestyle="-",
    label: str | None = None,
    break_on_phase: bool = False,
) -> None:
    first = True
    for start, end in _phase_segments(df, break_on_phase=break_on_phase):
        seg = df.iloc[start:end]
        ax.plot(
            seg["x"].to_numpy(dtype=np.float64),
            seg["z"].to_numpy(dtype=np.float64),
            seg["y"].to_numpy(dtype=np.float64),
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            label=label if first else "_nolegend_",
        )
        first = False


def plot_trajectory_3d(
    df_or_path,
    save_path: str | Path | None = None,
    trim_mode: str | None = "handoff_first_true",
    break_on_phase: bool = False,
):
    """Plot 3D trajectory with equal axis ratio.

    Display convention:
    - x/z are horizontal plane axes
    - y is vertical axis
    """
    apply_default_style()
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    df = trim_for_plot(df, trim_mode=trim_mode)

    fig = plt.figure(figsize=(6.2, 7.0))
    ax = fig.add_subplot(111, projection="3d")
    # Plot in (x, z, y) so vertical height is on z-axis, matching common 3D trajectory style.
    _plot_3d_segments(ax, df, color="#2f6db0", linewidth=2.0, break_on_phase=break_on_phase)
    ax.set_xlabel("x(m)", labelpad=6)
    ax.set_ylabel("y(m)", labelpad=6)
    ax.set_zlabel("z(m)", labelpad=8)

    # Fixed plotting domain requested by user:
    # horizontal: 1000 x 1000 m -> [-500, 500] for both x and y
    # vertical: 0 ~ 4000 m
    ax.set_xlim(-500.0, 500.0)
    ax.set_ylim(-500.0, 500.0)
    ax.set_zlim(0.0, 4000.0)
    ax.set_xticks([-500.0, 0.0, 500.0])
    ax.set_yticks([-500.0, 0.0, 500.0])
    ax.set_zticks([0.0, 1000.0, 2000.0, 3000.0, 4000.0])
    ax.tick_params(axis="both", which="major", labelsize=9, pad=1)
    ax.grid(True, alpha=0.35)

    if hasattr(ax, "set_box_aspect"):
        # Keep x/y equal and vertical stretched to reflect the 4000 m axis.
        ax.set_box_aspect((1.0, 1.0, 4.0))
    ax.view_init(elev=28, azim=58)
    ax.set_position([0.08, 0.04, 0.86, 0.92])

    # Keep clean style: no figure title and no legend.
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_trajectory_3d_compare(
    df_or_path,
    base_df_or_path,
    save_path: str | Path | None = None,
    trim_mode: str | None = "handoff_first_true",
    label: str = "PI-HRL",
    base_label: str = "pure guidance",
    color: str = "#2f6db0",
    base_color: str = "#d35400",
    break_on_phase: bool = False,
):
    """Plot PI-HRL and pure-guidance 3D trajectories with no inset zoom."""
    apply_default_style()
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    base_df = pd.read_csv(base_df_or_path) if isinstance(base_df_or_path, (str, Path)) else base_df_or_path
    df = trim_for_plot(df, trim_mode=trim_mode)
    base_df = trim_for_plot(base_df, trim_mode=trim_mode)

    fig = plt.figure(figsize=(6.5, 7.1))
    ax = fig.add_subplot(111, projection="3d")
    _plot_3d_segments(ax, df, color=color, linewidth=2.0, label=label, break_on_phase=break_on_phase)
    _plot_3d_segments(
        ax,
        base_df,
        color=base_color,
        linestyle=(0, (4, 2)),
        linewidth=1.8,
        label=base_label,
        break_on_phase=break_on_phase,
    )
    ax.set_xlabel("x(m)", labelpad=6)
    ax.set_ylabel("y(m)", labelpad=6)
    ax.set_zlabel("z(m)", labelpad=8)
    ax.set_xlim(-500.0, 500.0)
    ax.set_ylim(-500.0, 500.0)
    ax.set_zlim(0.0, 4000.0)
    ax.set_xticks([-500.0, 0.0, 500.0])
    ax.set_yticks([-500.0, 0.0, 500.0])
    ax.set_zticks([0.0, 1000.0, 2000.0, 3000.0, 4000.0])
    ax.tick_params(axis="both", which="major", labelsize=9, pad=1)
    ax.grid(True, alpha=0.35)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect((1.0, 1.0, 4.0))
    ax.view_init(elev=28, azim=58)
    ax.set_position([0.08, 0.04, 0.86, 0.92])
    ax.legend(loc="upper right")

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
