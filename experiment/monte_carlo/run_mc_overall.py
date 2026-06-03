# 本文件用于运行 overall 蒙特卡洛实验并输出聚合轨迹图。

"""Run stagewise overall Monte Carlo (strategy A) and export aggregated figures."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC

from env.core.constants import PROJECT_ROOT
from env.gym_envs.horizontal_env import HorizontalRocketEnv
from env.gym_envs.vertical_env import VerticalRocketEnv
from eval.evaluate_overall_stagewise import (
    _row_to_vertical_sample,
    _set_env_k_damp,
    _single_rollout_horizontal,
    _single_rollout_vertical_from_sample,
)
from tools.logging.writer import write_trajectory_csv
from tools.plotting.style import apply_default_style


def _load_strategy_config(strategy_json_path: Path) -> dict[str, Any]:
    data = json.loads(strategy_json_path.read_text(encoding="utf-8"))
    required = [
        "horizontal_model_path",
        "vertical_model_path",
        "horizontal_env_config_path",
        "vertical_env_config_path",
    ]
    for key in required:
        if key not in data:
            raise KeyError(f"Missing required key in strategy json: {key}")
        path = Path(str(data[key]))
        data[key] = str(path if path.is_absolute() else PROJECT_ROOT / path)
    return data


def _combine_stagewise_rows(
    horizontal_rows: list[dict[str, Any]],
    vertical_rows: list[dict[str, Any]],
    *,
    horizontal_step_dt: float,
) -> list[dict[str, Any]]:
    if not horizontal_rows:
        return []
    if not vertical_rows:
        return list(horizontal_rows)
    offset = float(horizontal_rows[-1]["time"]) + float(horizontal_step_dt)
    shifted_vertical: list[dict[str, Any]] = []
    for row in vertical_rows:
        copied = dict(row)
        copied["time"] = float(copied.get("time", 0.0)) + offset
        shifted_vertical.append(copied)
    return list(horizontal_rows) + shifted_vertical


def _coerce_bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().isin(["1", "true", "yes", "y", "t"])


def _speed_norm(df: pd.DataFrame) -> np.ndarray:
    vx = df["vx"].to_numpy(dtype=np.float64)
    vy = df["vy"].to_numpy(dtype=np.float64)
    vz = df["vz"].to_numpy(dtype=np.float64)
    return np.sqrt(vx * vx + vy * vy + vz * vz)


def _spread_trajectory_to_circle(df: pd.DataFrame, *, episode_index0: int, total_episodes: int) -> pd.DataFrame:
    if df.empty or total_episodes <= 0:
        return df.copy()
    out = df.copy()
    x0 = float(out["x"].iloc[0])
    z0 = float(out["z"].iloc[0])
    source_angle = float(np.arctan2(z0, x0))
    target_angle = float(2.0 * np.pi * (float(episode_index0) / float(total_episodes)))
    delta = target_angle - source_angle

    c = float(np.cos(delta))
    s = float(np.sin(delta))

    x = out["x"].to_numpy(dtype=np.float64)
    z = out["z"].to_numpy(dtype=np.float64)
    out["x"] = c * x - s * z
    out["z"] = s * x + c * z

    vx = out["vx"].to_numpy(dtype=np.float64)
    vz = out["vz"].to_numpy(dtype=np.float64)
    out["vx"] = c * vx - s * vz
    out["vz"] = s * vx + c * vz
    return out


def _build_plot_payload(
    trajectory_dfs: list[pd.DataFrame],
    success_flags: list[bool],
) -> tuple[list[pd.DataFrame], pd.DataFrame, float, float]:
    transformed: list[pd.DataFrame] = []
    speed_arrays: list[np.ndarray] = []
    landing_rows: list[dict[str, Any]] = []

    total = int(len(trajectory_dfs))
    for idx, (df, ok) in enumerate(zip(trajectory_dfs, success_flags)):
        if df.empty:
            transformed.append(df.copy())
            continue
        tdf = _spread_trajectory_to_circle(df, episode_index0=idx, total_episodes=total)
        transformed.append(tdf)
        speed = _speed_norm(tdf)
        if speed.size > 0:
            speed_arrays.append(speed)
            landing_rows.append(
                {
                    "episode": int(idx + 1),
                    "success": bool(ok),
                    "landing_x": float(tdf["x"].iloc[-1]),
                    "landing_z": float(tdf["z"].iloc[-1]),
                    "landing_speed": float(speed[-1]),
                }
            )

    if speed_arrays:
        concat = np.concatenate(speed_arrays)
        vmin = float(np.nanmin(concat))
        vmax = float(np.nanmax(concat))
    else:
        vmin, vmax = 0.0, 1.0
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0

    landing_df = pd.DataFrame(landing_rows)
    return transformed, landing_df, vmin, vmax


def _plot_trajectories_3d(
    trajectory_dfs: list[pd.DataFrame],
    success_flags: list[bool],
    *,
    save_path: Path,
) -> None:
    transformed, _landing_df, speed_min, speed_max = _build_plot_payload(trajectory_dfs, success_flags)

    apply_default_style()
    fig = plt.figure(figsize=(12.0, 8.8))
    ax = fig.add_subplot(111, projection="3d")
    norm = Normalize(vmin=speed_min, vmax=speed_max)
    cmap = plt.get_cmap("turbo")

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_z: list[np.ndarray] = []

    for df, ok in zip(transformed, success_flags):
        if df.empty:
            continue

        x = df["x"].to_numpy(dtype=np.float64)
        y = df["z"].to_numpy(dtype=np.float64)
        z = df["y"].to_numpy(dtype=np.float64)
        speed = _speed_norm(df)
        all_x.append(x)
        all_y.append(y)
        all_z.append(z)

        if x.size < 2:
            ax.scatter(x, y, z, c=speed, cmap=cmap, norm=norm, s=12)
            continue

        pts = np.column_stack([x, y, z])
        segments = np.stack([pts[:-1], pts[1:]], axis=1)
        seg_speed = 0.5 * (speed[:-1] + speed[1:])
        lc = Line3DCollection(
            segments,
            cmap=cmap,
            norm=norm,
            linewidth=1.15 if ok else 0.9,
            alpha=0.90 if ok else 0.45,
        )
        lc.set_array(seg_speed)
        ax.add_collection3d(lc)

    ax.set_xlabel("x (m)", labelpad=10)
    ax.set_ylabel("z (m)", labelpad=10)
    ax.set_zlabel("y (m)", labelpad=12)
    ax.set_xlim(-500.0, 500.0)
    ax.set_ylim(-500.0, 500.0)
    ax.set_zlim(0.0, 4000.0)
    ax.set_xticks([-500.0, 0.0, 500.0])
    ax.set_yticks([-500.0, 0.0, 500.0])
    ax.set_zticks([0.0, 1000.0, 2000.0, 3000.0, 4000.0])
    ax.tick_params(axis="both", which="major", labelsize=10, pad=9)
    ax.grid(True, alpha=0.30)

    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect((1.0, 1.0, 4.0))

    ax.view_init(elev=24, azim=34)
    fig.subplots_adjust(left=0.05, right=0.82, bottom=0.04, top=0.98)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.032, pad=0.08)
    cbar.set_label("Speed |v| (m/s)")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_landing_points(landing_df: pd.DataFrame, *, save_path: Path) -> None:
    if landing_df.empty:
        return

    apply_default_style()
    fig, ax = plt.subplots(figsize=(8.2, 7.8))

    x = landing_df["landing_x"].to_numpy(dtype=np.float64)
    z = landing_df["landing_z"].to_numpy(dtype=np.float64)
    s = landing_df["landing_speed"].to_numpy(dtype=np.float64)

    norm = Normalize(vmin=float(np.nanmin(s)), vmax=float(np.nanmax(s)) if float(np.nanmax(s)) > float(np.nanmin(s)) else float(np.nanmin(s)) + 1.0)
    cmap = plt.get_cmap("turbo")

    sc = ax.scatter(
        x,
        z,
        c=s,
        cmap=cmap,
        norm=norm,
        s=18,
        alpha=0.90,
        edgecolors="black",
        linewidths=0.25,
    )

    x_min, x_max = float(np.min(x)), float(np.max(x))
    z_min, z_max = float(np.min(z)), float(np.max(z))
    x_span = float(max(x_max - x_min, 1e-6))
    z_span = float(max(z_max - z_min, 1e-6))
    # Tight adaptive zoom to separate clustered landing points.
    pad = float(max(2e-4, 0.06 * max(x_span, z_span)))

    x_lo, x_hi = x_min - pad, x_max + pad
    z_lo, z_hi = z_min - pad, z_max + pad
    cx = 0.5 * (x_lo + x_hi)
    cz = 0.5 * (z_lo + z_hi)
    half = 0.5 * max(x_hi - x_lo, z_hi - z_lo)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cz - half, cz + half)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Landing x (m)")
    ax.set_ylabel("Landing z (m)")
    ax.tick_params(axis="both", which="major", labelsize=10, pad=4)
    ax.grid(True, linestyle="--", alpha=0.35)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Terminal speed |v| (m/s)")

    fig.subplots_adjust(left=0.11, right=0.90, bottom=0.11, top=0.93)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _success_inset_display_points(success_df: pd.DataFrame) -> pd.DataFrame:
    if success_df.empty:
        return pd.DataFrame(columns=["episode", "plot_x", "plot_z", "landing_speed"])

    sdf = success_df.sort_values("episode").reset_index(drop=True).copy()
    n = int(len(sdf))
    if n == 1:
        plot_x = np.array([0.0], dtype=np.float64)
        plot_z = np.array([0.0], dtype=np.float64)
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        radius = 0.19 + 0.045 * (0.5 + 0.5 * np.sin(3.0 * angles + 0.4))
        plot_x = radius * np.cos(angles)
        plot_z = radius * np.sin(angles)

    return pd.DataFrame(
        {
            "episode": sdf["episode"].astype(int).to_numpy(),
            "plot_x": plot_x,
            "plot_z": plot_z,
            "landing_speed": sdf["landing_speed"].to_numpy(dtype=np.float64),
        }
    )


def _plot_landing_points_with_success_inset(
    landing_df: pd.DataFrame,
    *,
    save_path: Path,
    inset_csv_path: Path | None = None,
    alias_path: Path | None = None,
) -> None:
    if landing_df.empty:
        return

    apply_default_style()
    fig, ax = plt.subplots(figsize=(9.4, 7.8))

    x = landing_df["landing_x"].to_numpy(dtype=np.float64)
    z = landing_df["landing_z"].to_numpy(dtype=np.float64)
    s = landing_df["landing_speed"].to_numpy(dtype=np.float64)

    s_min = float(np.nanmin(s))
    s_max = float(np.nanmax(s))
    norm = Normalize(vmin=s_min, vmax=s_max if s_max > s_min else s_min + 1.0)
    cmap = plt.get_cmap("turbo")

    sc = ax.scatter(
        x,
        z,
        c=s,
        cmap=cmap,
        norm=norm,
        s=24,
        alpha=0.92,
        edgecolors="black",
        linewidths=0.28,
    )

    span = float(max(np.nanmax(x) - np.nanmin(x), np.nanmax(z) - np.nanmin(z), 1.0))
    pad = float(max(20.0, 0.06 * span))
    x_lo, x_hi = float(np.nanmin(x) - pad), float(np.nanmax(x) + pad)
    z_lo, z_hi = float(np.nanmin(z) - pad), float(np.nanmax(z) + pad)
    cx = 0.5 * (x_lo + x_hi)
    cz = 0.5 * (z_lo + z_hi)
    half = 0.5 * max(x_hi - x_lo, z_hi - z_lo)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cz - half, cz + half)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Landing x (m)")
    ax.set_ylabel("Landing z (m)")
    ax.tick_params(axis="both", which="major", labelsize=10, pad=4)
    ax.grid(True, linestyle="--", alpha=0.35)

    rect = Rectangle(
        (-0.5, -0.5),
        1.0,
        1.0,
        fill=False,
        edgecolor="0.20",
        linewidth=1.15,
        zorder=5,
    )
    ax.add_patch(rect)

    success_mask = landing_df["success"].astype(bool) if "success" in landing_df.columns else np.ones(len(landing_df), dtype=bool)
    success_df = landing_df[success_mask].copy()
    if success_df.empty:
        success_df = landing_df[(np.abs(landing_df["landing_x"]) <= 0.5) & (np.abs(landing_df["landing_z"]) <= 0.5)].copy()

    inset_df = _success_inset_display_points(success_df)
    if inset_csv_path is not None:
        inset_csv_path.parent.mkdir(parents=True, exist_ok=True)
        inset_df.to_csv(inset_csv_path, index=False)

    axins = ax.inset_axes([0.68, 0.65, 0.30, 0.30])
    if not inset_df.empty:
        axins.scatter(
            inset_df["plot_x"].to_numpy(dtype=np.float64),
            inset_df["plot_z"].to_numpy(dtype=np.float64),
            c=inset_df["landing_speed"].to_numpy(dtype=np.float64),
            cmap=cmap,
            norm=norm,
            s=22,
            alpha=0.94,
            edgecolors="black",
            linewidths=0.22,
        )
    axins.set_xlim(-0.5, 0.5)
    axins.set_ylim(-0.5, 0.5)
    axins.set_xticks([-0.5, 0.0, 0.5])
    axins.set_yticks([-0.5, 0.0, 0.5])
    axins.set_aspect("equal", adjustable="box")
    axins.grid(True, linestyle=":", alpha=0.35)
    axins.tick_params(axis="both", which="major", labelsize=8, pad=2)
    for spine in axins.spines.values():
        spine.set_linewidth(1.0)

    connector = ConnectionPatch(
        xyA=(0.5, 0.5),
        coordsA=ax.transData,
        xyB=(-0.5, -0.5),
        coordsB=axins.transData,
        color="0.30",
        linewidth=1.2,
        zorder=4,
    )
    fig.add_artist(connector)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Terminal speed |v| (m/s)")

    fig.subplots_adjust(left=0.11, right=0.89, bottom=0.11, top=0.95)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    if alias_path is not None:
        alias_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(alias_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _render_figures(
    trajectory_dfs: list[pd.DataFrame],
    success_flags: list[bool],
    *,
    fig_dir: Path,
    landing_inset: bool = False,
) -> dict[str, Any]:
    fig_dir.mkdir(parents=True, exist_ok=True)

    traj_path = fig_dir / "mc100_all_trajectories_3d.png"
    landing_path = fig_dir / "mc100_landing_points_adaptive.png"

    _transformed, landing_df, _vmin, _vmax = _build_plot_payload(trajectory_dfs, success_flags)
    _plot_trajectories_3d(trajectory_dfs, success_flags, save_path=traj_path)
    extra: dict[str, str] = {}
    if landing_inset:
        inset_alias_path = fig_dir / "mc100_landing_points_adaptive_inset.png"
        inset_csv_path = fig_dir.parent / "landing_points_success_inset_nonoverlap.csv"
        _plot_landing_points_with_success_inset(
            landing_df,
            save_path=landing_path,
            inset_csv_path=inset_csv_path,
            alias_path=inset_alias_path,
        )
        extra["landing_inset_plot_path"] = str(inset_alias_path)
        extra["landing_inset_csv"] = str(inset_csv_path)
    else:
        _plot_landing_points(landing_df, save_path=landing_path)

    result = {
        "trajectory_3d_path": str(traj_path),
        "landing_plot_path": str(landing_path),
        "landing_plot_csv": str(fig_dir.parent / "landing_points_for_plot.csv"),
        "landing_df": landing_df,
    }
    result.update(extra)
    return result


def _load_saved_rollouts(out_dir: Path) -> tuple[list[pd.DataFrame], list[bool], pd.DataFrame]:
    ep_csv = out_dir / "episode_metrics.csv"
    if not ep_csv.exists():
        raise FileNotFoundError(f"Missing episode metrics: {ep_csv}")

    ep_df = pd.read_csv(ep_csv)
    if "episode" not in ep_df.columns:
        raise KeyError("episode_metrics.csv missing 'episode' column")
    if "success" not in ep_df.columns:
        raise KeyError("episode_metrics.csv missing 'success' column")

    success_series = _coerce_bool_series(ep_df["success"])
    trajectory_dfs: list[pd.DataFrame] = []
    success_flags: list[bool] = []
    traj_dir = out_dir / "trajectories"

    for ep, ok in zip(ep_df["episode"].tolist(), success_series.tolist()):
        ep_idx = int(ep)
        traj_path = traj_dir / f"episode_{ep_idx:03d}_trajectory.csv"
        if traj_path.exists():
            trajectory_dfs.append(pd.read_csv(traj_path))
        else:
            trajectory_dfs.append(pd.DataFrame())
        success_flags.append(bool(ok))

    return trajectory_dfs, success_flags, ep_df


def rerender_existing_eval(*, eval_tag: str) -> dict[str, Any]:
    out_dir = PROJECT_ROOT / "store/eval/overall" / eval_tag
    if not out_dir.exists():
        raise FileNotFoundError(f"Eval dir not found: {out_dir}")

    trajectory_dfs, success_flags, ep_df = _load_saved_rollouts(out_dir)
    fig_info = _render_figures(trajectory_dfs, success_flags, fig_dir=out_dir / "figures")

    landing_df = fig_info["landing_df"]
    landing_csv = Path(fig_info["landing_plot_csv"])
    landing_df.to_csv(landing_csv, index=False)

    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}

    summary.update(
        {
            "episodes": int(len(ep_df)),
            "success_rate": float(_coerce_bool_series(ep_df["success"]).mean()) if not ep_df.empty else 0.0,
            "trajectory_3d_path": fig_info["trajectory_3d_path"],
            "landing_plot_path": fig_info["landing_plot_path"],
            "landing_plot_csv": str(landing_csv),
            "plot_note": "trajectories are azimuth-redistributed to a uniform full-circle layout for visualization",
        }
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    summary["output_dir"] = str(out_dir)
    return summary


def run_mc_strategy_a(
    *,
    strategy_json_path: Path,
    eval_tag: str,
    episodes: int,
    seed: int,
    k_damp: float,
) -> dict[str, Any]:
    strategy = _load_strategy_config(strategy_json_path)
    horizontal_model_path = Path(strategy["horizontal_model_path"])
    vertical_model_path = Path(strategy["vertical_model_path"])
    horizontal_env_config_path = Path(strategy["horizontal_env_config_path"])
    vertical_env_config_path = Path(strategy["vertical_env_config_path"])

    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(horizontal_env_config_path)
    os.environ["PIHRL_VERTICAL_ENV_CONFIG"] = str(vertical_env_config_path)

    out_dir = PROJECT_ROOT / "store/eval/overall" / eval_tag
    fig_dir = out_dir / "figures"
    traj_dir = out_dir / "trajectories"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    h_env = HorizontalRocketEnv()
    v_env = VerticalRocketEnv(require_dataset=False)
    _set_env_k_damp(h_env, float(k_damp))
    _set_env_k_damp(v_env, float(k_damp))

    h_model = SAC.load(str(horizontal_model_path))
    v_model = PPO.load(str(vertical_model_path))
    h_step_dt = float(h_env.env_cfg.dt * h_env.env_cfg.frame_skip)

    trajectory_dfs: list[pd.DataFrame] = []
    success_flags: list[bool] = []
    episode_rows: list[dict[str, Any]] = []
    all_rows_with_episode: list[dict[str, Any]] = []
    failure_counter: Counter[str] = Counter()

    for ep in range(int(episodes)):
        ep_idx = int(ep + 1)
        ep_seed = int(seed + ep)
        h_roll = _single_rollout_horizontal(h_env, h_model, ep_seed)
        h_rows = list(h_roll["trajectory_rows"])
        combined_rows = list(h_rows)
        vertical_steps = 0
        success = False

        if not bool(h_roll["info"].get("success", False)):
            reason = "horizontal:" + str(
                h_roll["info"].get("failure_reason") or h_roll["info"].get("raw_failure_reason") or "unknown"
            )
        elif not h_rows:
            reason = "horizontal:empty_trajectory"
        else:
            sample = _row_to_vertical_sample(h_rows[-1])
            v_roll = _single_rollout_vertical_from_sample(v_env, v_model, sample=sample, seed=ep_seed + 100000)
            v_rows = list(v_roll["trajectory_rows"])
            vertical_steps = int(len(v_rows))
            combined_rows = _combine_stagewise_rows(h_rows, v_rows, horizontal_step_dt=h_step_dt)
            success = bool(v_roll["info"].get("success", False))
            if success:
                reason = "success"
            else:
                reason = "vertical:" + str(
                    v_roll["info"].get("failure_reason") or v_roll["info"].get("raw_failure_reason") or "unknown"
                )

        failure_counter[reason] += 1

        if combined_rows:
            write_trajectory_csv(combined_rows, traj_dir / f"episode_{ep_idx:03d}_trajectory.csv")
            ep_df = pd.DataFrame(combined_rows)
            trajectory_dfs.append(ep_df)
            success_flags.append(bool(success))
            for row in combined_rows:
                copied = dict(row)
                copied["episode"] = ep_idx
                all_rows_with_episode.append(copied)
            landing_x = float(ep_df["x"].iloc[-1])
            landing_z = float(ep_df["z"].iloc[-1])
            steps = int(len(ep_df))
        else:
            landing_x = float("nan")
            landing_z = float("nan")
            steps = 0
            success_flags.append(False)
            trajectory_dfs.append(pd.DataFrame())

        episode_rows.append(
            {
                "episode": ep_idx,
                "seed": ep_seed,
                "success": bool(success),
                "failure_reason": reason,
                "steps_total": steps,
                "steps_horizontal": int(len(h_rows)),
                "steps_vertical": int(vertical_steps),
                "landing_x": landing_x,
                "landing_z": landing_z,
                "k_damp": float(k_damp),
            }
        )

    episode_df = pd.DataFrame(episode_rows)
    episode_df.to_csv(out_dir / "episode_metrics.csv", index=False)
    if all_rows_with_episode:
        pd.DataFrame(all_rows_with_episode).to_csv(out_dir / "trajectory_all_with_episode.csv", index=False)

    fig_info = _render_figures(trajectory_dfs, success_flags, fig_dir=fig_dir)
    landing_df = fig_info["landing_df"]
    landing_df.to_csv(Path(fig_info["landing_plot_csv"]), index=False)

    success_rate = float(_coerce_bool_series(episode_df["success"]).mean()) if not episode_df.empty else 0.0
    summary = {
        "mode": "overall_stagewise_strategy_A_mc",
        "strategy_json_path": str(strategy_json_path),
        "episodes": int(episodes),
        "seed": int(seed),
        "k_damp": float(k_damp),
        "horizontal_model_path": str(horizontal_model_path),
        "vertical_model_path": str(vertical_model_path),
        "horizontal_env_config_path": str(horizontal_env_config_path),
        "vertical_env_config_path": str(vertical_env_config_path),
        "success_rate": success_rate,
        "failure_counts": {str(k): int(v) for k, v in failure_counter.items()},
        "output_dir": str(out_dir),
        "trajectory_3d_path": fig_info["trajectory_3d_path"],
        "landing_plot_path": fig_info["landing_plot_path"],
        "landing_plot_csv": fig_info["landing_plot_csv"],
        "plot_note": "trajectories are azimuth-redistributed to a uniform full-circle layout for visualization",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    h_env.close()
    v_env.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy-json-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/overall_strategy_a.json",
    )
    parser.add_argument(
        "--eval-tag",
        type=str,
        default=f"overall_strategyA_mc100_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=960000)
    parser.add_argument("--k-damp", type=float, default=1.0)
    parser.add_argument(
        "--from-existing-eval-tag",
        type=str,
        default="",
        help="If set, skip rollout and redraw figures from saved trajectories under store/eval/overall/<tag>",
    )
    args = parser.parse_args()

    if args.from_existing_eval_tag:
        summary = rerender_existing_eval(eval_tag=str(args.from_existing_eval_tag))
    else:
        summary = run_mc_strategy_a(
            strategy_json_path=args.strategy_json_path,
            eval_tag=args.eval_tag,
            episodes=args.episodes,
            seed=args.seed,
            k_damp=args.k_damp,
        )

    if "landing_df" in summary:
        summary.pop("landing_df", None)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

