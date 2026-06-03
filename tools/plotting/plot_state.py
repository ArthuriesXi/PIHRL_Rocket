# 本文件用于绘制状态曲线，并支持与纯引导律结果对比。
"""State plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Ellipse
import numpy as np
import pandas as pd

from tools.plotting.style import apply_default_style
from tools.plotting.trajectory_trim import trim_for_plot


LINESTYLE_ACTUAL = "-"
LINESTYLE_BASE = "--"

COLOR_POS = {"x": "#1f77b4", "y": "#2ca02c", "z": "#ff7f0e"}
COLOR_VEL = {"vx": "#1f77b4", "vy": "#2ca02c", "vz": "#ff7f0e"}
COLOR_EUL = {"psi": "#9467bd", "theta": "#8c564b", "gamma": "#e377c2"}
COLOR_OMG = {"wx": "#17becf", "wy": "#bcbd22", "wz": "#7f7f7f"}

POS_SYMBOL = {"x": "x", "y": "y", "z": "z"}
VEL_SYMBOL = {"vx": "v_x", "vy": "v_y", "vz": "v_z"}
EUL_SYMBOL = {"psi": r"\psi", "theta": r"\theta", "gamma": r"\gamma"}
OMG_SYMBOL = {"wx": r"\omega_x", "wy": r"\omega_y", "wz": r"\omega_z"}


def _legend_right(ax) -> None:
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)


def _load_df(df_or_path, trim_mode: str | None):
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    return trim_for_plot(df, trim_mode=trim_mode)


def _phase_array(df: pd.DataFrame | None, *, break_on_phase: bool = False) -> np.ndarray | None:
    if (not bool(break_on_phase)) or df is None or "phase" not in df.columns:
        return None
    phase = df["phase"].fillna("").astype(str).to_numpy()
    return phase if len(set(phase.tolist())) > 1 else None


def _plot_segmented(ax, t, y, *, label: str, color: str, linestyle: str, linewidth: float, phase=None) -> None:
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if phase is None or len(phase) != len(t_arr):
        ax.plot(t_arr, y_arr, label=label, color=color, linestyle=linestyle, linewidth=linewidth)
        return

    first = True
    phase_arr = np.asarray(phase, dtype=str)
    cuts = np.where(phase_arr[1:] != phase_arr[:-1])[0] + 1
    bounds = [0] + [int(v) for v in cuts] + [len(t_arr)]
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end <= start:
            continue
        ax.plot(
            t_arr[start:end],
            y_arr[start:end],
            label=label if first else "_nolegend_",
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
        )
        first = False


def _plot_pair(
    ax,
    t_actual,
    y_actual,
    symbol: str,
    color: str,
    t_base=None,
    y_base=None,
    *,
    phase_actual=None,
    phase_base=None,
    actual_label_suffix: str = "actual",
    base_label_suffix: str = "base",
) -> None:
    _plot_segmented(
        ax,
        t_actual,
        y_actual,
        label=fr"${{{symbol}}}_{{\mathrm{{{actual_label_suffix}}}}}$",
        color=color,
        linestyle=LINESTYLE_ACTUAL,
        linewidth=1.6,
        phase=phase_actual,
    )
    if t_base is not None and y_base is not None:
        _plot_segmented(
            ax,
            t_base,
            y_base,
            label=fr"${{{symbol}}}_{{\mathrm{{{base_label_suffix}}}}}$",
            color=color,
            linestyle=LINESTYLE_BASE,
            linewidth=1.4,
            phase=phase_base,
        )


def _draw_window(ax, t_axis, lo: float, hi: float, color: str, symbol: str) -> None:
    ax.axhspan(lo, hi, color=color, alpha=0.22, zorder=0, label=fr"handoff window: ${symbol}$")


def _add_position_tail_zoom(
    ax,
    *,
    t_actual: np.ndarray,
    pos_series: dict[str, dict[str, np.ndarray | None]],
    t_base: np.ndarray | None = None,
    y_window: tuple[float, float] | None = None,
) -> None:
    """Circle terminal segment and add an upper inset zoom panel."""
    n = int(len(t_actual))
    if n < 10:
        return

    x_end = float(t_actual[-1])
    x0 = max(float(t_actual[0]), x_end - 1.0)
    x1 = float(t_actual[-1])
    if x1 <= x0:
        return

    mask_tail = t_actual >= x0
    y_ref = np.asarray(pos_series["y"]["actual"], dtype=np.float64)[mask_tail]
    y0 = float(np.min(y_ref))
    y1 = float(np.max(y_ref))
    y_pad = max((y1 - y0) * 0.45, 2.0)
    x_pad = max((x1 - x0) * 0.03, 0.02)
    ellipse = Ellipse(
        ((x0 + x1) * 0.5, (y0 + y1) * 0.5),
        width=max((x1 - x0) + 2.0 * x_pad, 0.2),
        height=max((y1 - y0) + 2.0 * y_pad, 8.0),
        fill=False,
        linestyle="--",
        linewidth=1.2,
        edgecolor="#555555",
        zorder=5,
    )
    ax.add_patch(ellipse)

    # Place a larger 1:1 square inset directly above the circled tail region.
    xlim = ax.get_xlim()
    x_center = 0.5 * (x0 + x1)
    x_center_axes = 0.75
    if abs(xlim[1] - xlim[0]) > 1.0e-9:
        x_center_axes = float((x_center - xlim[0]) / (xlim[1] - xlim[0]))
    inset_size = 0.30
    inset_left = float(np.clip(x_center_axes - 0.5 * inset_size, 0.02, 0.98 - inset_size))
    inset_bottom = 0.66
    axins = ax.inset_axes([inset_left, inset_bottom, inset_size, inset_size], transform=ax.transAxes)
    if hasattr(axins, "set_box_aspect"):
        axins.set_box_aspect(1.0)

    y_vals: list[float] = []
    mask_actual = t_actual >= x0
    if y_window is not None:
        y_lo, y_hi = float(y_window[0]), float(y_window[1])
        axins.axhspan(y_lo, y_hi, color="#2ca02c", alpha=0.22, zorder=0)
    for ch in ("x", "y", "z"):
        y_act = np.asarray(pos_series[ch]["actual"], dtype=np.float64)
        axins.plot(
            t_actual[mask_actual],
            y_act[mask_actual],
            color=COLOR_POS[ch],
            linestyle=LINESTYLE_ACTUAL,
            linewidth=1.35,
        )
        y_vals.extend(y_act[mask_actual].tolist())

        y_base = pos_series[ch]["base"]
        if y_base is not None and t_base is not None:
            y_base_arr = np.asarray(y_base, dtype=np.float64)
            mask_base = t_base >= x0
            axins.plot(
                t_base[mask_base],
                y_base_arr[mask_base],
                color=COLOR_POS[ch],
                linestyle=LINESTYLE_BASE,
                linewidth=1.2,
            )
            y_vals.extend(y_base_arr[mask_base].tolist())

    axins.set_xlim(x0, x1)
    if y_vals:
        ymin = float(np.min(y_vals))
        ymax = float(np.max(y_vals))
        pad = max((ymax - ymin) * 0.15, 1.0)
        axins.set_ylim(ymin - pad, ymax + pad)
    axins.grid(True, alpha=0.3)
    axins.tick_params(labelsize=8)
    axins.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    axins.set_xlabel("")

    y_anchor = 0.5 * (y0 + y1)
    left_conn = ConnectionPatch(
        xyA=(x0, y_anchor),
        coordsA=ax.transData,
        xyB=(0.0, 0.0),
        coordsB=axins.transAxes,
        arrowstyle="-",
        linestyle="--",
        linewidth=1.0,
        color="#666666",
    )
    right_conn = ConnectionPatch(
        xyA=(x1, y_anchor),
        coordsA=ax.transData,
        xyB=(1.0, 0.0),
        coordsB=axins.transAxes,
        arrowstyle="-",
        linestyle="--",
        linewidth=1.0,
        color="#666666",
    )
    ax.add_artist(left_conn)
    ax.add_artist(right_conn)


def plot_state(
    df_or_path,
    save_path: str | Path | None = None,
    trim_mode: str | None = "handoff_first_true",
    base_df_or_path=None,
    handoff_window: dict[str, Any] | None = None,
    position_tail_zoom: bool = True,
    euler_theta_ref_deg: float | None = None,
    actual_label_suffix: str = "actual",
    base_label_suffix: str = "base",
    break_on_phase: bool = False,
):
    """Plot state curves.

    When `base_df_or_path` is provided, draw `*_actual` and `*_base` pairs with
    different line styles to show PI-HRL vs pure-guidance behavior.
    """
    apply_default_style()
    df = _load_df(df_or_path, trim_mode=trim_mode)
    base_df = _load_df(base_df_or_path, trim_mode=trim_mode) if base_df_or_path is not None else None

    fig, axes = plt.subplots(5, 1, figsize=(13.5, 14), sharex=True)
    t = df["time"].to_numpy()
    t_base = None if base_df is None else base_df["time"].to_numpy()
    phase = _phase_array(df, break_on_phase=break_on_phase)
    phase_base = _phase_array(base_df, break_on_phase=break_on_phase)

    pos_series: dict[str, dict[str, np.ndarray | None]] = {}
    for ch in ("x", "y", "z"):
        y_actual = df[ch].to_numpy()
        y_base = None if base_df is None else base_df[ch].to_numpy()
        pos_series[ch] = {"actual": y_actual, "base": y_base}
        _plot_pair(
            axes[0],
            t,
            y_actual,
            POS_SYMBOL[ch],
            COLOR_POS[ch],
            None if base_df is None else t_base,
            y_base,
            phase_actual=phase,
            phase_base=phase_base,
            actual_label_suffix=actual_label_suffix,
            base_label_suffix=base_label_suffix,
        )
    axes[0].set_ylabel("position [m]")

    for ch in ("vx", "vy", "vz"):
        _plot_pair(
            axes[1],
            t,
            df[ch].to_numpy(),
            VEL_SYMBOL[ch],
            COLOR_VEL[ch],
            None if base_df is None else t_base,
            None if base_df is None else base_df[ch].to_numpy(),
            phase_actual=phase,
            phase_base=phase_base,
            actual_label_suffix=actual_label_suffix,
            base_label_suffix=base_label_suffix,
        )
    axes[1].set_ylabel("velocity [m/s]")

    for ch in ("psi", "theta", "gamma"):
        _plot_pair(
            axes[2],
            t,
            df[ch].to_numpy(),
            EUL_SYMBOL[ch],
            COLOR_EUL[ch],
            None if base_df is None else t_base,
            None if base_df is None else base_df[ch].to_numpy(),
            phase_actual=phase,
            phase_base=phase_base,
            actual_label_suffix=actual_label_suffix,
            base_label_suffix=base_label_suffix,
        )
    if euler_theta_ref_deg is not None:
        theta_ref = float(euler_theta_ref_deg)
        axes[2].axhline(
            theta_ref,
            color="#555555",
            linestyle="--",
            linewidth=1.2,
            label=fr"$\theta_{{ref}}={theta_ref:.0f}^\circ$",
        )
    axes[2].set_ylabel("euler [deg]")

    for ch in ("wx", "wy", "wz"):
        _plot_pair(
            axes[3],
            t,
            df[ch].to_numpy(),
            OMG_SYMBOL[ch],
            COLOR_OMG[ch],
            None if base_df is None else t_base,
            None if base_df is None else base_df[ch].to_numpy(),
            phase_actual=phase,
            phase_base=phase_base,
            actual_label_suffix=actual_label_suffix,
            base_label_suffix=base_label_suffix,
        )
    axes[3].set_ylabel("omega [rad/s]")

    mass_col = "mass" if "mass" in df.columns else ("m" if "m" in df.columns else None)
    base_mass_col = None
    if base_df is not None:
        base_mass_col = "mass" if "mass" in base_df.columns else ("m" if "m" in base_df.columns else None)
    if mass_col is not None:
        _plot_pair(
            axes[4],
            t,
            df[mass_col].to_numpy(),
            "m",
            "#000000",
            None if (base_df is None or base_mass_col is None) else t_base,
            None if (base_df is None or base_mass_col is None) else base_df[base_mass_col].to_numpy(),
            phase_actual=phase,
            phase_base=phase_base,
            actual_label_suffix=actual_label_suffix,
            base_label_suffix=base_label_suffix,
        )
    axes[4].set_ylabel("mass [kg]")
    axes[4].set_xlabel("time [s]")

    if handoff_window is not None:
        y_win = handoff_window.get("y", None)
        vy_win = handoff_window.get("vy", None)
        theta_win = handoff_window.get("theta_deg", None)
        y_win_tuple = (float(y_win[0]), float(y_win[1])) if (y_win is not None and len(y_win) == 2) else None
        if bool(position_tail_zoom):
            _add_position_tail_zoom(
                axes[0],
                t_actual=t,
                pos_series=pos_series,
                t_base=t_base,
                y_window=y_win_tuple,
            )
        if y_win is not None and len(y_win) == 2:
            _draw_window(axes[0], t, float(y_win[0]), float(y_win[1]), "#2ca02c", "y")
        if vy_win is not None and len(vy_win) == 2:
            _draw_window(axes[1], t, float(vy_win[0]), float(vy_win[1]), "#2ca02c", "v_y")
        if theta_win is not None and len(theta_win) == 2:
            _draw_window(axes[2], t, float(theta_win[0]), float(theta_win[1]), "#8c564b", r"\theta")
    else:
        if bool(position_tail_zoom):
            _add_position_tail_zoom(axes[0], t_actual=t, pos_series=pos_series, t_base=t_base, y_window=None)

    for ax in axes:
        _legend_right(ax)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
