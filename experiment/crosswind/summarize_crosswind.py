"""Summarize crosswind results and draw continuous success-rate heatmap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from env.core.constants import PROJECT_ROOT
from tools.plotting.style import apply_default_style


def _prepare_regular_grid(case_df: pd.DataFrame, value_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    speeds = np.array(sorted(case_df["wind_speed"].dropna().astype(float).unique().tolist()), dtype=np.float64)
    directions = np.array(
        sorted(case_df["wind_direction_deg"].dropna().astype(float).unique().tolist()),
        dtype=np.float64,
    )
    pivot = (
        case_df.pivot_table(index="wind_speed", columns="wind_direction_deg", values=value_col, aggfunc="mean")
        .reindex(index=speeds, columns=directions)
        .astype(float)
    )
    values = pivot.to_numpy(dtype=np.float64)
    return speeds, directions, values


def _build_dense_periodic_grid(
    speeds: np.ndarray,
    directions: np.ndarray,
    values: np.ndarray,
    *,
    dense_dir_points: int = 721,
    dense_speed_points: int = 401,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("values must be a 2D matrix")
    if len(speeds) != values.shape[0] or len(directions) != values.shape[1]:
        raise ValueError("grid shape does not match speeds/directions size")

    # Close periodic direction seam at 360 deg.
    dir_ext = np.concatenate([directions, [float(directions[0] + 360.0)]], axis=0)
    values_ext = np.concatenate([values, values[:, :1]], axis=1)

    dense_dirs = np.linspace(float(directions[0]), float(directions[0] + 360.0), int(max(2, dense_dir_points)))
    dense_speeds = np.linspace(float(np.min(speeds)), float(np.max(speeds)), int(max(2, dense_speed_points)))

    row_interp = np.vstack([np.interp(dense_dirs, dir_ext, row) for row in values_ext])
    dense = np.empty((dense_speeds.size, dense_dirs.size), dtype=np.float64)
    for j in range(dense_dirs.size):
        dense[:, j] = np.interp(dense_speeds, speeds, row_interp[:, j])

    return dense_speeds, dense_dirs, dense


def render_success_heatmap(
    *,
    case_metrics_csv: Path,
    output_dir: Path,
    title: str = "",
    value_col: str = "success_rate",
) -> dict[str, Any]:
    case_df = pd.read_csv(case_metrics_csv)
    if value_col not in case_df.columns:
        raise KeyError(f"Column not found in case metrics: {value_col}")

    speeds, directions, values = _prepare_regular_grid(case_df, value_col=value_col)
    if values.size == 0:
        raise RuntimeError("No crosswind case values found for heatmap.")
    if np.isnan(values).any():
        raise RuntimeError("Crosswind grid has missing values; cannot draw full heatmap.")

    values_pct = values * 100.0
    dense_speeds, dense_dirs, dense_pct = _build_dense_periodic_grid(
        speeds,
        directions,
        values_pct,
        dense_dir_points=721,
        dense_speed_points=401,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = output_dir / "crosswind_success_rate_heatmap_continuous.png"
    dense_grid_csv_path = output_dir / "crosswind_success_rate_dense_grid.csv"
    raw_grid_csv_path = output_dir / "crosswind_success_rate_raw_grid.csv"

    dense_df = pd.DataFrame(
        dense_pct,
        index=[float(v) for v in dense_speeds.tolist()],
        columns=[float(v) for v in dense_dirs.tolist()],
    )
    dense_df.index.name = "wind_speed"
    dense_df.to_csv(dense_grid_csv_path, index=True)

    raw_df = pd.DataFrame(
        values_pct,
        index=[float(v) for v in speeds.tolist()],
        columns=[float(v) for v in directions.tolist()],
    )
    raw_df.index.name = "wind_speed"
    raw_df.to_csv(raw_grid_csv_path, index=True)

    apply_default_style()
    fig, ax = plt.subplots(figsize=(12.4, 6.0))

    vmin = float(np.nanmin(values_pct))
    vmax = float(np.nanmax(values_pct))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        vmin, vmax = 0.0, 100.0
    if vmax <= vmin:
        # A flat heatmap (for example an ideal upper-bound baseline at 100%)
        # should still use the physical success-rate range instead of 100-101%.
        if 0.0 <= vmin <= 100.0:
            vmin, vmax = 0.0, 100.0
        else:
            vmax = vmin + 1.0

    im = ax.imshow(
        dense_pct,
        origin="lower",
        aspect="auto",
        extent=[float(dense_dirs[0]), float(dense_dirs[-1]), float(dense_speeds[0]), float(dense_speeds[-1])],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
    )

    dir_mesh, speed_mesh = np.meshgrid(directions, speeds)
    raw_colors = values_pct.reshape(-1)
    ax.scatter(
        dir_mesh.reshape(-1),
        speed_mesh.reshape(-1),
        c=raw_colors,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        s=34,
        edgecolors="black",
        linewidths=0.35,
        alpha=0.95,
    )

    if str(title).strip():
        ax.set_title(title, fontsize=13)
    ax.set_xlabel(r"$\psi_{\mathrm{wind}}\ (^\circ)$")
    ax.set_ylabel(r"$V_{\mathrm{wind}}\ (\mathrm{m/s})$")
    ax.set_xlim(float(dense_dirs[0]), float(dense_dirs[-1]))
    ax.set_ylim(float(dense_speeds[0]), float(dense_speeds[-1]))
    ax.set_yticks([float(v) for v in speeds.tolist()])
    ax.set_xticks([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 360.0])
    ax.set_xticklabels(["0", "45", "90", "135", "180", "225", "270", "315", "360"])
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.034, pad=0.02)
    cbar.set_label("Success rate (%)")

    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    return {
        "heatmap_path": str(heatmap_path),
        "dense_grid_csv_path": str(dense_grid_csv_path),
        "raw_grid_csv_path": str(raw_grid_csv_path),
        "note": "continuous color map created by periodic-direction interpolation (0-360 deg) and speed interpolation",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-metrics-csv",
        type=Path,
        default=PROJECT_ROOT / "store/eval/overall/overall_strategyA_crosswind_latest/case_metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "store/eval/overall/overall_strategyA_crosswind_latest/figures",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Overall Strategy A Crosswind Success Rate",
    )
    parser.add_argument("--value-col", type=str, default="success_rate")
    args = parser.parse_args()

    info = render_success_heatmap(
        case_metrics_csv=args.case_metrics_csv,
        output_dir=args.output_dir,
        title=str(args.title),
        value_col=str(args.value_col),
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
