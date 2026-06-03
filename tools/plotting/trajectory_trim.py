# 本文件用于根据日志规则自动截取用于出图的有效轨迹区间。

"""Trajectory trim helpers for plotting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _infer_handoff_window_mask(df: pd.DataFrame) -> np.ndarray | None:
    """Infer stage1 handoff-window validity from state columns.

    Fallback when `handoff_window_step_ok` is absent in exported csv.
    """
    required = ["x", "z", "vx", "vz", "theta", "gamma", "y", "vy"]
    if any(col not in df.columns for col in required):
        return None

    x = pd.to_numeric(df["x"], errors="coerce")
    z = pd.to_numeric(df["z"], errors="coerce")
    vx = pd.to_numeric(df["vx"], errors="coerce")
    vz = pd.to_numeric(df["vz"], errors="coerce")
    theta = pd.to_numeric(df["theta"], errors="coerce")
    gamma = pd.to_numeric(df["gamma"], errors="coerce")
    y = pd.to_numeric(df["y"], errors="coerce")
    # Guardrail: vertical-stage success trajectories are typically low-altitude
    # (around 20~70 m) and should not be trimmed by stage1 handoff logic.
    y_max = float(np.nanmax(y.to_numpy(dtype=np.float64))) if len(y) > 0 else np.nan
    if np.isfinite(y_max) and y_max <= 100.0:
        return None
    vy = pd.to_numeric(df["vy"], errors="coerce")

    mask = (
        x.between(-5.0, 5.0)
        & z.between(-5.0, 5.0)
        & vx.between(-1.0, 1.0)
        & vz.between(-1.0, 1.0)
        & theta.between(-93.0, -87.0)
        & (gamma.abs() <= 10.0)
        & y.between(50.0, 70.0)
        & vy.between(-35.0, -20.0)
    )
    return mask.fillna(False).to_numpy(dtype=bool)


def trim_for_plot(df: pd.DataFrame, trim_mode: str | None = None) -> pd.DataFrame:
    """Return a trimmed dataframe for plotting.

    Supported trim modes:
    - None / "none": no trim
    - "handoff_first_true": keep rows up to the first handoff-window-valid step
    """
    mode = "none" if trim_mode is None else str(trim_mode).strip().lower()
    if mode in {"", "none"}:
        return df

    if mode == "handoff_first_true":
        if "handoff_window_step_ok" in df.columns:
            mask = (
                pd.to_numeric(df["handoff_window_step_ok"], errors="coerce")
                .fillna(0.0)
                .astype(bool)
                .to_numpy()
            )
        else:
            mask = _infer_handoff_window_mask(df)
            if mask is None:
                return df
        idx = np.where(mask)[0]
        if idx.size == 0:
            return df
        cut = int(idx[0])
        return df.iloc[: cut + 1].copy()

    return df
