# 本文件用于绘制火箭质量变化曲线。

"""Mass plotting utility."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tools.plotting.style import apply_default_style
from tools.plotting.trajectory_trim import trim_for_plot


def _phase_array(df: pd.DataFrame, *, break_on_phase: bool = False) -> np.ndarray | None:
    if (not bool(break_on_phase)) or "phase" not in df.columns:
        return None
    phase = df["phase"].fillna("").astype(str).to_numpy()
    return phase if len(set(phase.tolist())) > 1 else None


def _plot_segmented(ax, t, y, *, label: str, color: str, linewidth: float, linestyle="-", phase=None) -> None:
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if phase is None or len(phase) != len(t_arr):
        ax.plot(t_arr, y_arr, label=label, color=color, linewidth=linewidth, linestyle=linestyle)
        return
    phase_arr = np.asarray(phase, dtype=str)
    cuts = np.where(phase_arr[1:] != phase_arr[:-1])[0] + 1
    bounds = [0] + [int(v) for v in cuts] + [len(t_arr)]
    first = True
    for start, end in zip(bounds[:-1], bounds[1:]):
        ax.plot(
            t_arr[start:end],
            y_arr[start:end],
            label=label if first else "_nolegend_",
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
        )
        first = False


def plot_mass(
    df_or_path,
    save_path: str | Path | None = None,
    trim_mode: str | None = "handoff_first_true",
    break_on_phase: bool = False,
):
    """Plot mass-time curve."""
    apply_default_style()
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    df = trim_for_plot(df, trim_mode=trim_mode)
    fig, ax = plt.subplots(figsize=(8, 4))
    _plot_segmented(
        ax,
        df["time"],
        df["mass"],
        label="mass",
        color="#000000",
        linewidth=1.8,
        phase=_phase_array(df, break_on_phase=break_on_phase),
    )
    ax.set_xlabel("time [s]")
    ax.set_ylabel("mass [kg]")
    ax.legend()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_mass_compare(
    df_or_path,
    base_df_or_path,
    save_path: str | Path | None = None,
    trim_mode: str | None = "handoff_first_true",
    label: str = "PI-HRL actual",
    base_label: str = "pure guidance",
    break_on_phase: bool = False,
):
    """Plot PI-HRL mass curve with pure-guidance comparison."""
    apply_default_style()
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    base_df = pd.read_csv(base_df_or_path) if isinstance(base_df_or_path, (str, Path)) else base_df_or_path
    df = trim_for_plot(df, trim_mode=trim_mode)
    base_df = trim_for_plot(base_df, trim_mode=trim_mode)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    _plot_segmented(
        ax,
        df["time"],
        df["mass"],
        label=label,
        color="#000000",
        linewidth=1.8,
        phase=_phase_array(df, break_on_phase=break_on_phase),
    )
    _plot_segmented(
        ax,
        base_df["time"],
        base_df["mass"],
        label=base_label,
        color="#666666",
        linestyle=(0, (4, 2)),
        linewidth=1.6,
        phase=_phase_array(base_df, break_on_phase=break_on_phase),
    )
    ax.set_xlabel("time [s]")
    ax.set_ylabel("mass [kg]")
    ax.legend()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
