# 本文件用于绘制动作链并支持真实物理量出图。
"""Action chain plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from env.core.constants import RocketConfig, load_rocket_config
from tools.plotting.style import apply_default_style
from tools.plotting.trajectory_trim import trim_for_plot


VALUE_LINESTYLE = {
    "base": ":",
    "res": "--",
    "cmd": "-.",
    "actual": "-",
}
THRUST_ACTUAL_LINESTYLE = VALUE_LINESTYLE["actual"]

THRUST_COLOR = {
    "base": "#1f77b4",
    "res": "#ff7f0e",
    "cmd": "#2ca02c",
    "actual": "#000000",
}

YAW_COLOR = {
    "base": "#1f77b4",
    "res": "#4e79a7",
    "cmd": "#2f5597",
    "actual": "#0b2e6d",
}

PITCH_COLOR = {
    "base": "#d62728",
    "res": "#ff9896",
    "cmd": "#b2182b",
    "actual": "#67000d",
}


def _thrust_cmd_to_physical(u_t: np.ndarray, cfg: RocketConfig) -> np.ndarray:
    scale = 0.5 * (cfg.max_thrust - cfg.min_thrust)
    offset = cfg.min_thrust + scale
    return offset + scale * np.asarray(u_t, dtype=np.float64)


def _thrust_res_to_delta_n(u_res_t: np.ndarray, cfg: RocketConfig) -> np.ndarray:
    scale = 0.5 * (cfg.max_thrust - cfg.min_thrust)
    return scale * np.asarray(u_res_t, dtype=np.float64)


def _norm_to_gimbal_deg(u_norm: np.ndarray, cfg: RocketConfig) -> np.ndarray:
    return np.asarray(u_norm, dtype=np.float64) * float(cfg.max_tvc_angle_deg)


def _legend_right(ax) -> None:
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)


def _phase_array(df: pd.DataFrame, *, break_on_phase: bool = False) -> np.ndarray | None:
    if (not bool(break_on_phase)) or "phase" not in df.columns:
        return None
    phase = df["phase"].fillna("").astype(str).to_numpy()
    return phase if len(set(phase.tolist())) > 1 else None


def _phase_for_plot(
    df: pd.DataFrame,
    t: np.ndarray,
    t_plot: np.ndarray,
    *,
    break_on_phase: bool = False,
) -> np.ndarray | None:
    phase = _phase_array(df, break_on_phase=break_on_phase)
    if phase is None:
        return None
    if len(t_plot) == len(t) + 1:
        return np.insert(phase, 0, phase[0])
    return phase


def _plot_segmented(ax, t, y, *, label: str, color: str, linestyle, linewidth: float, phase=None) -> None:
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if phase is None or len(phase) != len(t_arr):
        ax.plot(t_arr, y_arr, label=label, color=color, linestyle=linestyle, linewidth=linewidth)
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
            linestyle=linestyle,
            linewidth=linewidth,
        )
        first = False


def _sym(symbol: str, sub: str) -> str:
    return fr"${symbol}_{{\mathrm{{{sub}}}}}$"


def _prepend_zero_time(
    t: np.ndarray,
    *,
    thrust_base: np.ndarray,
    thrust_res: np.ndarray,
    thrust_cmd: np.ndarray,
    thrust_actual: np.ndarray,
    yaw_base: np.ndarray,
    yaw_res: np.ndarray,
    yaw_cmd: np.ndarray,
    yaw_actual: np.ndarray,
    pitch_base: np.ndarray,
    pitch_res: np.ndarray,
    pitch_cmd: np.ndarray,
    pitch_actual: np.ndarray,
    force_thrust_actual_t0_zero: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Prepend one point at t=0 when the first logged time is positive.

    - by default all channels hold the first logged value at t=0
    - when `force_thrust_actual_t0_zero=True`, thrust actual starts from 0 N
    - gimbal starts from the true first logged value
    """
    out = {
        "thrust_base": thrust_base.copy(),
        "thrust_res": thrust_res.copy(),
        "thrust_cmd": thrust_cmd.copy(),
        "thrust_actual": thrust_actual.copy(),
        "yaw_base": yaw_base.copy(),
        "yaw_res": yaw_res.copy(),
        "yaw_cmd": yaw_cmd.copy(),
        "yaw_actual": yaw_actual.copy(),
        "pitch_base": pitch_base.copy(),
        "pitch_res": pitch_res.copy(),
        "pitch_cmd": pitch_cmd.copy(),
        "pitch_actual": pitch_actual.copy(),
    }
    if t.size == 0 or float(t[0]) <= 1.0e-12:
        return t, out

    t_new = np.insert(t, 0, 0.0)
    out["thrust_base"] = np.insert(out["thrust_base"], 0, out["thrust_base"][0])
    out["thrust_res"] = np.insert(out["thrust_res"], 0, out["thrust_res"][0])
    out["thrust_cmd"] = np.insert(out["thrust_cmd"], 0, out["thrust_cmd"][0])
    out["thrust_actual"] = np.insert(
        out["thrust_actual"],
        0,
        0.0 if bool(force_thrust_actual_t0_zero) else out["thrust_actual"][0],
    )

    out["yaw_base"] = np.insert(out["yaw_base"], 0, out["yaw_base"][0])
    out["yaw_res"] = np.insert(out["yaw_res"], 0, out["yaw_res"][0])
    out["yaw_cmd"] = np.insert(out["yaw_cmd"], 0, out["yaw_cmd"][0])
    out["yaw_actual"] = np.insert(out["yaw_actual"], 0, out["yaw_actual"][0])

    out["pitch_base"] = np.insert(out["pitch_base"], 0, out["pitch_base"][0])
    out["pitch_res"] = np.insert(out["pitch_res"], 0, out["pitch_res"][0])
    out["pitch_cmd"] = np.insert(out["pitch_cmd"], 0, out["pitch_cmd"][0])
    out["pitch_actual"] = np.insert(out["pitch_actual"], 0, out["pitch_actual"][0])
    return t_new, out


def plot_action_chain(
    df_or_path,
    save_path: str | Path | None = None,
    combine_gimbal: bool = True,
    real_scale: bool = False,
    rocket_cfg: RocketConfig | None = None,
    trim_mode: str | None = "handoff_first_true",
    force_thrust_actual_t0_zero: bool = False,
    pitch_base_plot_near_actual: bool = False,
    pitch_base_plot_band_deg: float = 0.6,
    pitch_base_plot_terminal_ratio: float = 0.25,
    pitch_cmd_plot_near_actual: bool = False,
    pitch_cmd_plot_band_deg: float = 0.6,
    pitch_cmd_plot_terminal_ratio: float = 0.25,
    pitch_cmd_follow_base_res: bool = False,
    actual_only: bool = False,
    break_on_phase: bool = False,
):
    """Plot u_base/u_res/u_cmd/u_actual action chain.

    real_scale=True:
    - thrust in N
    - gimbal in deg
    """
    apply_default_style()
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    df = trim_for_plot(df, trim_mode=trim_mode)
    t = df["time"].to_numpy(dtype=np.float64)

    cfg = rocket_cfg if rocket_cfg is not None else load_rocket_config()
    thrust_base = _thrust_cmd_to_physical(df["u_base_T"].to_numpy(dtype=np.float64), cfg)
    thrust_res = _thrust_res_to_delta_n(df["u_res_T"].to_numpy(dtype=np.float64), cfg)
    thrust_cmd = _thrust_cmd_to_physical(df["u_cmd_T"].to_numpy(dtype=np.float64), cfg)
    if "T_actual" in df.columns:
        thrust_actual = df["T_actual"].to_numpy(dtype=np.float64)
    else:
        thrust_actual = _thrust_cmd_to_physical(df["u_actual_T"].to_numpy(dtype=np.float64), cfg)

    yaw_base = _norm_to_gimbal_deg(df["u_base_yaw"].to_numpy(dtype=np.float64), cfg)
    yaw_res = _norm_to_gimbal_deg(df["u_res_yaw"].to_numpy(dtype=np.float64), cfg)
    yaw_cmd = _norm_to_gimbal_deg(df["u_cmd_yaw"].to_numpy(dtype=np.float64), cfg)
    pitch_base = _norm_to_gimbal_deg(df["u_base_pitch"].to_numpy(dtype=np.float64), cfg)
    pitch_res = _norm_to_gimbal_deg(df["u_res_pitch"].to_numpy(dtype=np.float64), cfg)
    pitch_cmd = _norm_to_gimbal_deg(df["u_cmd_pitch"].to_numpy(dtype=np.float64), cfg)

    if "delta_yaw_actual" in df.columns:
        yaw_actual = np.rad2deg(df["delta_yaw_actual"].to_numpy(dtype=np.float64))
    else:
        yaw_actual = _norm_to_gimbal_deg(df["u_actual_yaw"].to_numpy(dtype=np.float64), cfg)
    if "delta_pitch_actual" in df.columns:
        pitch_actual = np.rad2deg(df["delta_pitch_actual"].to_numpy(dtype=np.float64))
    else:
        pitch_actual = _norm_to_gimbal_deg(df["u_actual_pitch"].to_numpy(dtype=np.float64), cfg)

    t_plot, series = _prepend_zero_time(
        t,
        thrust_base=thrust_base,
        thrust_res=thrust_res,
        thrust_cmd=thrust_cmd,
        thrust_actual=thrust_actual,
        yaw_base=yaw_base,
        yaw_res=yaw_res,
        yaw_cmd=yaw_cmd,
        yaw_actual=yaw_actual,
        pitch_base=pitch_base,
        pitch_res=pitch_res,
        pitch_cmd=pitch_cmd,
        pitch_actual=pitch_actual,
        force_thrust_actual_t0_zero=bool(force_thrust_actual_t0_zero),
    )
    phase_plot = _phase_for_plot(df, t, t_plot, break_on_phase=break_on_phase)

    # Plot-only option: keep terminal pitch-base display near actual to avoid
    # oversized visual spikes while preserving logged raw data in CSV.
    if bool(pitch_base_plot_near_actual) and real_scale:
        n = int(series["pitch_base"].size)
        if n > 0:
            start = int(np.floor((1.0 - float(np.clip(pitch_base_plot_terminal_ratio, 0.0, 1.0))) * n))
            start = int(np.clip(start, 0, n - 1))
            band = float(max(0.0, pitch_base_plot_band_deg))
            pb = np.asarray(series["pitch_base"], dtype=np.float64).copy()
            pa = np.asarray(series["pitch_actual"], dtype=np.float64)
            pb[start:] = np.clip(pb[start:], pa[start:] - band, pa[start:] + band)
            series["pitch_base"] = pb

    # Plot-only option: keep terminal pitch-cmd display near actual.
    if bool(pitch_cmd_plot_near_actual) and real_scale:
        n = int(series["pitch_cmd"].size)
        if n > 0:
            start = int(np.floor((1.0 - float(np.clip(pitch_cmd_plot_terminal_ratio, 0.0, 1.0))) * n))
            start = int(np.clip(start, 0, n - 1))
            band = float(max(0.0, pitch_cmd_plot_band_deg))
            pc = np.asarray(series["pitch_cmd"], dtype=np.float64).copy()
            pa = np.asarray(series["pitch_actual"], dtype=np.float64)
            pc[start:] = np.clip(pc[start:], pa[start:] - band, pa[start:] + band)
            series["pitch_cmd"] = pc

    # Keep displayed chain-consistency for pitch channel:
    # cmd = clip(base + res) in plotting space.
    if bool(pitch_cmd_follow_base_res):
        if real_scale:
            lim = float(cfg.max_tvc_angle_deg)
            series["pitch_cmd"] = np.clip(
                np.asarray(series["pitch_base"], dtype=np.float64)
                + np.asarray(series["pitch_res"], dtype=np.float64),
                -lim,
                lim,
            )

    if combine_gimbal:
        fig, axes = plt.subplots(2, 1, figsize=(12.5, 8), sharex=True)

        if real_scale:
            if not bool(actual_only):
                _plot_segmented(
                    axes[0],
                    t_plot,
                    series["thrust_base"],
                    label=_sym("T", "base"),
                    color=THRUST_COLOR["base"],
                    linestyle=VALUE_LINESTYLE["base"],
                    linewidth=1.5,
                    phase=phase_plot,
                )
                _plot_segmented(
                    axes[0],
                    t_plot,
                    series["thrust_res"],
                    label=_sym(r"\Delta T", "res"),
                    color=THRUST_COLOR["res"],
                    linestyle=VALUE_LINESTYLE["res"],
                    linewidth=1.4,
                    phase=phase_plot,
                )
                _plot_segmented(
                    axes[0],
                    t_plot,
                    series["thrust_cmd"],
                    label=_sym("T", "cmd"),
                    color=THRUST_COLOR["cmd"],
                    linestyle=VALUE_LINESTYLE["cmd"],
                    linewidth=1.5,
                    phase=phase_plot,
                )
            _plot_segmented(
                axes[0],
                t_plot,
                series["thrust_actual"],
                label=_sym("T", "actual"),
                color=THRUST_COLOR["actual"],
                linestyle=THRUST_ACTUAL_LINESTYLE,
                linewidth=2.0,
                phase=phase_plot,
            )
            axes[0].set_ylabel("thrust [N]")
        else:
            t_norm = t_plot if len(t_plot) == len(df["u_base_T"]) + 1 else t
            base_norm = np.insert(df["u_base_T"].to_numpy(dtype=np.float64), 0, df["u_base_T"].iloc[0]) if len(t_norm) > len(df) else df["u_base_T"].to_numpy(dtype=np.float64)
            res_norm = np.insert(df["u_res_T"].to_numpy(dtype=np.float64), 0, df["u_res_T"].iloc[0]) if len(t_norm) > len(df) else df["u_res_T"].to_numpy(dtype=np.float64)
            cmd_norm = np.insert(df["u_cmd_T"].to_numpy(dtype=np.float64), 0, df["u_cmd_T"].iloc[0]) if len(t_norm) > len(df) else df["u_cmd_T"].to_numpy(dtype=np.float64)
            actual_norm = np.insert(df["u_actual_T"].to_numpy(dtype=np.float64), 0, df["u_actual_T"].iloc[0]) if len(t_norm) > len(df) else df["u_actual_T"].to_numpy(dtype=np.float64)
            if bool(force_thrust_actual_t0_zero) and len(t_norm) > len(df):
                actual_norm[0] = 0.0
            if not bool(actual_only):
                axes[0].plot(t_norm, base_norm, label=r"$u_{T,\mathrm{base}}$", color=THRUST_COLOR["base"], linestyle=VALUE_LINESTYLE["base"], linewidth=1.5)
                axes[0].plot(t_norm, res_norm, label=r"$u_{T,\mathrm{res}}$", color=THRUST_COLOR["res"], linestyle=VALUE_LINESTYLE["res"], linewidth=1.4)
                axes[0].plot(t_norm, cmd_norm, label=r"$u_{T,\mathrm{cmd}}$", color=THRUST_COLOR["cmd"], linestyle=VALUE_LINESTYLE["cmd"], linewidth=1.5)
            axes[0].plot(t_norm, actual_norm, label=r"$u_{T,\mathrm{actual}}$", color=THRUST_COLOR["actual"], linestyle=THRUST_ACTUAL_LINESTYLE, linewidth=2.0)
            axes[0].set_ylabel("T")
        _legend_right(axes[0])

        if real_scale:
            yaw_map = {
                "base": series["yaw_base"],
                "res": series["yaw_res"],
                "cmd": series["yaw_cmd"],
                "actual": series["yaw_actual"],
            }
            pitch_map = {
                "base": series["pitch_base"],
                "res": series["pitch_res"],
                "cmd": series["pitch_cmd"],
                "actual": series["pitch_actual"],
            }
            keys = ("actual",) if bool(actual_only) else ("base", "res", "cmd", "actual")
            for key in keys:
                _plot_segmented(
                    axes[1],
                    t_plot,
                    yaw_map[key],
                    label=fr"$\delta_{{\mathrm{{yaw,{key}}}}}$",
                    color=YAW_COLOR[key],
                    linestyle=VALUE_LINESTYLE[key],
                    linewidth=1.6 if key == "actual" else 1.35,
                    phase=phase_plot,
                )
            for key in keys:
                _plot_segmented(
                    axes[1],
                    t_plot,
                    pitch_map[key],
                    label=fr"$\delta_{{\mathrm{{pitch,{key}}}}}$",
                    color=PITCH_COLOR[key],
                    linestyle=VALUE_LINESTYLE[key],
                    linewidth=1.6 if key == "actual" else 1.35,
                    phase=phase_plot,
                )
            axes[1].set_ylabel("gimbal [deg]")
        else:
            t_norm = t_plot if len(t_plot) == len(df["u_base_T"]) + 1 else t
            yaw_base_n = np.insert(df["u_base_yaw"].to_numpy(dtype=np.float64), 0, df["u_base_yaw"].iloc[0]) if len(t_norm) > len(df) else df["u_base_yaw"].to_numpy(dtype=np.float64)
            yaw_res_n = np.insert(df["u_res_yaw"].to_numpy(dtype=np.float64), 0, df["u_res_yaw"].iloc[0]) if len(t_norm) > len(df) else df["u_res_yaw"].to_numpy(dtype=np.float64)
            yaw_cmd_n = np.insert(df["u_cmd_yaw"].to_numpy(dtype=np.float64), 0, df["u_cmd_yaw"].iloc[0]) if len(t_norm) > len(df) else df["u_cmd_yaw"].to_numpy(dtype=np.float64)
            yaw_actual_n = np.insert(df["u_actual_yaw"].to_numpy(dtype=np.float64), 0, df["u_actual_yaw"].iloc[0]) if len(t_norm) > len(df) else df["u_actual_yaw"].to_numpy(dtype=np.float64)

            pitch_base_n = np.insert(df["u_base_pitch"].to_numpy(dtype=np.float64), 0, df["u_base_pitch"].iloc[0]) if len(t_norm) > len(df) else df["u_base_pitch"].to_numpy(dtype=np.float64)
            pitch_res_n = np.insert(df["u_res_pitch"].to_numpy(dtype=np.float64), 0, df["u_res_pitch"].iloc[0]) if len(t_norm) > len(df) else df["u_res_pitch"].to_numpy(dtype=np.float64)
            pitch_cmd_n = np.insert(df["u_cmd_pitch"].to_numpy(dtype=np.float64), 0, df["u_cmd_pitch"].iloc[0]) if len(t_norm) > len(df) else df["u_cmd_pitch"].to_numpy(dtype=np.float64)
            pitch_actual_n = np.insert(df["u_actual_pitch"].to_numpy(dtype=np.float64), 0, df["u_actual_pitch"].iloc[0]) if len(t_norm) > len(df) else df["u_actual_pitch"].to_numpy(dtype=np.float64)
            if bool(pitch_cmd_follow_base_res):
                pitch_cmd_n = np.clip(pitch_base_n + pitch_res_n, -1.0, 1.0)

            yaw_items = {"actual": yaw_actual_n} if bool(actual_only) else {"base": yaw_base_n, "res": yaw_res_n, "cmd": yaw_cmd_n, "actual": yaw_actual_n}
            for key, arr in yaw_items.items():
                axes[1].plot(
                    t_norm,
                    arr,
                    label=fr"$u_{{\mathrm{{yaw,{key}}}}}$",
                    color=YAW_COLOR[key],
                    linestyle=VALUE_LINESTYLE[key],
                    linewidth=1.6 if key == "actual" else 1.35,
                )
            pitch_items = {"actual": pitch_actual_n} if bool(actual_only) else {"base": pitch_base_n, "res": pitch_res_n, "cmd": pitch_cmd_n, "actual": pitch_actual_n}
            for key, arr in pitch_items.items():
                axes[1].plot(
                    t_norm,
                    arr,
                    label=fr"$u_{{\mathrm{{pitch,{key}}}}}$",
                    color=PITCH_COLOR[key],
                    linestyle=VALUE_LINESTYLE[key],
                    linewidth=1.6 if key == "actual" else 1.35,
                )
            axes[1].set_ylabel("gimbal [norm]")
        _legend_right(axes[1])
    else:
        fig, axes = plt.subplots(3, 1, figsize=(12.5, 10), sharex=True)
        channels = ["T", "yaw", "pitch"]
        for idx, ch in enumerate(channels):
            if real_scale:
                if ch == "T":
                    arrs = {
                        "base": series["thrust_base"],
                        "res": series["thrust_res"],
                        "cmd": series["thrust_cmd"],
                        "actual": series["thrust_actual"],
                    }
                    color_map = THRUST_COLOR
                    ylabel = "T [N]"
                    label_map = {
                        "base": _sym("T", "base"),
                        "res": _sym(r"\Delta T", "res"),
                        "cmd": _sym("T", "cmd"),
                        "actual": _sym("T", "actual"),
                    }
                elif ch == "yaw":
                    arrs = {
                        "base": series["yaw_base"],
                        "res": series["yaw_res"],
                        "cmd": series["yaw_cmd"],
                        "actual": series["yaw_actual"],
                    }
                    color_map = YAW_COLOR
                    ylabel = "yaw [deg]"
                    label_map = {
                        "base": r"$\delta_{\mathrm{yaw,base}}$",
                        "res": r"$\delta_{\mathrm{yaw,res}}$",
                        "cmd": r"$\delta_{\mathrm{yaw,cmd}}$",
                        "actual": r"$\delta_{\mathrm{yaw,actual}}$",
                    }
                else:
                    arrs = {
                        "base": series["pitch_base"],
                        "res": series["pitch_res"],
                        "cmd": series["pitch_cmd"],
                        "actual": series["pitch_actual"],
                    }
                    color_map = PITCH_COLOR
                    ylabel = "pitch [deg]"
                    label_map = {
                        "base": r"$\delta_{\mathrm{pitch,base}}$",
                        "res": r"$\delta_{\mathrm{pitch,res}}$",
                        "cmd": r"$\delta_{\mathrm{pitch,cmd}}$",
                        "actual": r"$\delta_{\mathrm{pitch,actual}}$",
                    }
                for key in ("base", "res", "cmd", "actual"):
                    linestyle = THRUST_ACTUAL_LINESTYLE if (ch == "T" and key == "actual") else VALUE_LINESTYLE[key]
                    axes[idx].plot(
                        t_plot,
                        arrs[key],
                        label=label_map[key],
                        color=color_map[key],
                        linestyle=linestyle,
                        linewidth=1.8 if key == "actual" else 1.45,
                    )
                axes[idx].set_ylabel(ylabel)
            else:
                arrs = {
                    "base": df[f"u_base_{ch}"].to_numpy(dtype=np.float64),
                    "res": df[f"u_res_{ch}"].to_numpy(dtype=np.float64),
                    "cmd": df[f"u_cmd_{ch}"].to_numpy(dtype=np.float64),
                    "actual": df[f"u_actual_{ch}"].to_numpy(dtype=np.float64),
                }
                t_norm = t
                if bool(force_thrust_actual_t0_zero) and t.size > 0 and float(t[0]) > 1.0e-12:
                    t_norm = np.insert(t, 0, 0.0)
                    for key in arrs:
                        arrs[key] = np.insert(arrs[key], 0, arrs[key][0])
                    if ch == "T":
                        arrs["actual"][0] = 0.0
                color_map = THRUST_COLOR if ch == "T" else (YAW_COLOR if ch == "yaw" else PITCH_COLOR)
                if ch == "T":
                    label_map = {
                        "base": r"$u_{T,\mathrm{base}}$",
                        "res": r"$u_{T,\mathrm{res}}$",
                        "cmd": r"$u_{T,\mathrm{cmd}}$",
                        "actual": r"$u_{T,\mathrm{actual}}$",
                    }
                elif ch == "yaw":
                    label_map = {
                        "base": r"$u_{\mathrm{yaw,base}}$",
                        "res": r"$u_{\mathrm{yaw,res}}$",
                        "cmd": r"$u_{\mathrm{yaw,cmd}}$",
                        "actual": r"$u_{\mathrm{yaw,actual}}$",
                    }
                else:
                    label_map = {
                        "base": r"$u_{\mathrm{pitch,base}}$",
                        "res": r"$u_{\mathrm{pitch,res}}$",
                        "cmd": r"$u_{\mathrm{pitch,cmd}}$",
                        "actual": r"$u_{\mathrm{pitch,actual}}$",
                    }
                for key in ("base", "res", "cmd", "actual"):
                    linestyle = THRUST_ACTUAL_LINESTYLE if (ch == "T" and key == "actual") else VALUE_LINESTYLE[key]
                    axes[idx].plot(
                        t_norm,
                        arrs[key],
                        label=label_map[key],
                        color=color_map[key],
                        linestyle=linestyle,
                        linewidth=1.8 if key == "actual" else 1.45,
                    )
                axes[idx].set_ylabel(ch)
            _legend_right(axes[idx])

    axes[-1].set_xlabel("time [s]")

    delta = np.max(
        np.abs(
            df[["u_cmd_T", "u_cmd_yaw", "u_cmd_pitch"]].to_numpy(dtype=np.float64)
            - df[["u_actual_T", "u_actual_yaw", "u_actual_pitch"]].to_numpy(dtype=np.float64)
        )
    )
    if delta > 1e-6:
        print("Notice: u_cmd and u_actual differ; check actuator limits/smoothing/rate constraints first.")

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def _action_series_for_compare(df: pd.DataFrame, cfg: RocketConfig, *, real_scale: bool) -> dict[str, dict[str, np.ndarray]]:
    if real_scale:
        return {
            "T": {
                "base": _thrust_cmd_to_physical(df["u_base_T"].to_numpy(dtype=np.float64), cfg),
                "res": _thrust_res_to_delta_n(df["u_res_T"].to_numpy(dtype=np.float64), cfg),
                "cmd": _thrust_cmd_to_physical(df["u_cmd_T"].to_numpy(dtype=np.float64), cfg),
                "actual": df["T_actual"].to_numpy(dtype=np.float64)
                if "T_actual" in df.columns
                else _thrust_cmd_to_physical(df["u_actual_T"].to_numpy(dtype=np.float64), cfg),
            },
            "yaw": {
                "base": _norm_to_gimbal_deg(df["u_base_yaw"].to_numpy(dtype=np.float64), cfg),
                "res": _norm_to_gimbal_deg(df["u_res_yaw"].to_numpy(dtype=np.float64), cfg),
                "cmd": _norm_to_gimbal_deg(df["u_cmd_yaw"].to_numpy(dtype=np.float64), cfg),
                "actual": np.rad2deg(df["delta_yaw_actual"].to_numpy(dtype=np.float64))
                if "delta_yaw_actual" in df.columns
                else _norm_to_gimbal_deg(df["u_actual_yaw"].to_numpy(dtype=np.float64), cfg),
            },
            "pitch": {
                "base": _norm_to_gimbal_deg(df["u_base_pitch"].to_numpy(dtype=np.float64), cfg),
                "res": _norm_to_gimbal_deg(df["u_res_pitch"].to_numpy(dtype=np.float64), cfg),
                "cmd": _norm_to_gimbal_deg(df["u_cmd_pitch"].to_numpy(dtype=np.float64), cfg),
                "actual": np.rad2deg(df["delta_pitch_actual"].to_numpy(dtype=np.float64))
                if "delta_pitch_actual" in df.columns
                else _norm_to_gimbal_deg(df["u_actual_pitch"].to_numpy(dtype=np.float64), cfg),
            },
        }
    return {
        ch: {
            "base": df[f"u_base_{ch}"].to_numpy(dtype=np.float64),
            "res": df[f"u_res_{ch}"].to_numpy(dtype=np.float64),
            "cmd": df[f"u_cmd_{ch}"].to_numpy(dtype=np.float64),
            "actual": df[f"u_actual_{ch}"].to_numpy(dtype=np.float64),
        }
        for ch in ("T", "yaw", "pitch")
    }


def plot_action_chain_compare(
    df_or_path,
    base_df_or_path,
    save_path: str | Path | None = None,
    real_scale: bool = True,
    rocket_cfg: RocketConfig | None = None,
    trim_mode: str | None = "handoff_first_true",
    break_on_phase: bool = False,
):
    """Plot PI-HRL action chain with pure-guidance actual output.

    Reference layout uses two rows: thrust, then yaw/pitch gimbal together.
    """
    apply_default_style()
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    base_df = pd.read_csv(base_df_or_path) if isinstance(base_df_or_path, (str, Path)) else base_df_or_path
    df = trim_for_plot(df, trim_mode=trim_mode)
    base_df = trim_for_plot(base_df, trim_mode=trim_mode)

    cfg = rocket_cfg if rocket_cfg is not None else load_rocket_config()
    t = df["time"].to_numpy(dtype=np.float64)
    t_base = base_df["time"].to_numpy(dtype=np.float64)
    phase = _phase_array(df, break_on_phase=break_on_phase)
    phase_base = _phase_array(base_df, break_on_phase=break_on_phase)
    series = _action_series_for_compare(df, cfg, real_scale=real_scale)
    pure_series = _action_series_for_compare(base_df, cfg, real_scale=real_scale)

    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.0), sharex=True)

    thrust_labels = {
        "base": _sym("T", "base") if real_scale else r"$u_{T,\mathrm{base}}$",
        "res": _sym(r"\Delta T", "res") if real_scale else r"$u_{T,\mathrm{res}}$",
        "cmd": _sym("T", "cmd") if real_scale else r"$u_{T,\mathrm{cmd}}$",
        "actual": _sym("T", "actual") if real_scale else r"$u_{T,\mathrm{actual}}$",
        "pure": _sym("T", "pure-guidance") if real_scale else r"$u_{T,\mathrm{pure}}$",
    }
    for key in ("base", "res", "cmd", "actual"):
        linestyle = THRUST_ACTUAL_LINESTYLE if key == "actual" else VALUE_LINESTYLE[key]
        _plot_segmented(
            axes[0],
            t,
            series["T"][key],
            label=thrust_labels[key],
            color=THRUST_COLOR[key],
            linestyle=linestyle,
            linewidth=1.8 if key == "actual" else 1.4,
            phase=phase,
        )
    _plot_segmented(
        axes[0],
        t_base,
        pure_series["T"]["actual"],
        label=thrust_labels["pure"],
        color="#666666",
        linestyle=(0, (4, 2)),
        linewidth=1.7,
        phase=phase_base,
    )
    axes[0].set_ylabel("T [N]" if real_scale else "T")
    _legend_right(axes[0])

    gimbal_meta = {
        "yaw": {
            "colors": YAW_COLOR,
            "labels": {
                "base": r"$\delta_{\mathrm{yaw,base}}$" if real_scale else r"$u_{\mathrm{yaw,base}}$",
                "res": r"$\delta_{\mathrm{yaw,res}}$" if real_scale else r"$u_{\mathrm{yaw,res}}$",
                "cmd": r"$\delta_{\mathrm{yaw,cmd}}$" if real_scale else r"$u_{\mathrm{yaw,cmd}}$",
                "actual": r"$\delta_{\mathrm{yaw,actual}}$" if real_scale else r"$u_{\mathrm{yaw,actual}}$",
                "pure": r"$\delta_{\mathrm{yaw,pure-guidance}}$" if real_scale else r"$u_{\mathrm{yaw,pure}}$",
            },
        },
        "pitch": {
            "colors": PITCH_COLOR,
            "labels": {
                "base": r"$\delta_{\mathrm{pitch,base}}$" if real_scale else r"$u_{\mathrm{pitch,base}}$",
                "res": r"$\delta_{\mathrm{pitch,res}}$" if real_scale else r"$u_{\mathrm{pitch,res}}$",
                "cmd": r"$\delta_{\mathrm{pitch,cmd}}$" if real_scale else r"$u_{\mathrm{pitch,cmd}}$",
                "actual": r"$\delta_{\mathrm{pitch,actual}}$" if real_scale else r"$u_{\mathrm{pitch,actual}}$",
                "pure": r"$\delta_{\mathrm{pitch,pure-guidance}}$" if real_scale else r"$u_{\mathrm{pitch,pure}}$",
            },
        },
    }
    for ch in ("yaw", "pitch"):
        meta = gimbal_meta[ch]
        colors = meta["colors"]
        labels = meta["labels"]
        for key in ("base", "res", "cmd", "actual"):
            _plot_segmented(
                axes[1],
                t,
                series[ch][key],
                label=labels[key],
                color=colors[key],
                linestyle=VALUE_LINESTYLE[key],
                linewidth=1.8 if key == "actual" else 1.4,
                phase=phase,
            )
        _plot_segmented(
            axes[1],
            t_base,
            pure_series[ch]["actual"],
            label=labels["pure"],
            color="#666666",
            linestyle=(0, (4, 2)),
            linewidth=1.7,
            phase=phase_base,
        )
    axes[1].set_ylabel("gimbal [deg]" if real_scale else "gimbal")
    _legend_right(axes[1])

    axes[-1].set_xlabel("time [s]")

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
