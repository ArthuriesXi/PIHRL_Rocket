# 本文件用于定义阶段任务目标与窗口配置读取。

"""Task definitions for different stages."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env.core.constants import load_yaml


@dataclass
class StageTask:
    """Stage task target and success windows."""

    name: str
    target_position: np.ndarray
    target_velocity: np.ndarray
    success_window: dict


def _training_table() -> dict:
    return load_yaml("config/tables/table_07_training_eval.yaml")["training_eval"]


def make_horizontal_task() -> StageTask:
    """Build stage1 horizontal task from yaml."""
    table = _training_table()["horizontal"]
    window = table["handoff_window"]
    target_cfg = table.get("guidance_target", {})
    target_position = target_cfg.get("position", [0.0, 55.0, 0.0])
    target_velocity = target_cfg.get("velocity", [0.0, -25.0, 0.0])
    return StageTask(
        name="horizontal",
        target_position=np.array(target_position, dtype=np.float64),
        target_velocity=np.array(target_velocity, dtype=np.float64),
        success_window=window,
    )


def make_vertical_task() -> StageTask:
    """Build stage0 vertical task from yaml."""
    table = _training_table()["vertical"]
    window = table["terminal_window"]
    y_target = 0.5 * (float(window["y"][0]) + float(window["y"][1]))
    vy_lo = float(window["vy"][0])
    vy_hi = float(window["vy"][1])
    # Use terminal-window midpoint for vertical target speed.
    vy_target = 0.5 * (vy_lo + vy_hi)
    return StageTask(
        name="vertical",
        target_position=np.array([0.0, y_target, 0.0], dtype=np.float64),
        target_velocity=np.array([0.0, vy_target, 0.0], dtype=np.float64),
        success_window=window,
    )
