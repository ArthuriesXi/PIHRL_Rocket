# 本文件用于实现 stage0/vertical 初始状态采样与样本读取。

"""Vertical initial state sampler from stage1 success samples."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import pandas as pd

from env.core.constants import PROJECT_ROOT, load_yaml
from env.core.state import RocketState
from env.dynamics.quaternion import euler_to_quat, quat_normalize, quat_to_euler


STATE_COLUMNS = ["x", "y", "z", "vx", "vy", "vz", "q0", "q1", "q2", "q3", "wx", "wy", "wz", "mass"]
ACTION_COLUMNS = [
    "u_base_T",
    "u_base_yaw",
    "u_base_pitch",
    "u_res_T",
    "u_res_yaw",
    "u_res_pitch",
    "u_cmd_T",
    "u_cmd_yaw",
    "u_cmd_pitch",
    "u_actual_T",
    "u_actual_yaw",
    "u_actual_pitch",
    "T_actual",
    "delta_yaw_actual",
    "delta_pitch_actual",
]


@dataclass
class VerticalInitialSample:
    """Stage0 initial condition sampled from a stage1 terminal row."""

    state: RocketState
    actions: dict[str, np.ndarray | float]
    source_path: str
    source_index: int


def _sanitize_inherited_quaternion(q_raw: np.ndarray) -> np.ndarray:
    """Round-trip inherited quaternion through euler and normalize."""
    q_in = quat_normalize(np.asarray(q_raw, dtype=np.float64).reshape(4))
    psi, theta, gamma = quat_to_euler(q_in)
    q_round = euler_to_quat(float(psi), float(theta), float(gamma))
    # Quaternion sign has two equivalent representations; keep near original.
    if float(np.dot(q_round, q_in)) < 0.0:
        q_round = -q_round
    return quat_normalize(q_round)


def _fallback_vertical_state() -> RocketState:
    guide = load_yaml("config/tables/table_03_guidance_initial_case.yaml")["guidance_initial_case"]
    psi, theta, gamma = [np.deg2rad(v) for v in guide["euler_deg"]["value"]]
    return RocketState(
        position=np.array([0.0, 55.0, 0.0], dtype=np.float64),
        velocity=np.array([0.0, -25.0, 0.0], dtype=np.float64),
        quaternion=euler_to_quat(psi, theta, gamma),
        omega=np.asarray(guide["omega"]["value"], dtype=np.float64),
        mass=float(guide["mass"]["value"]),
    )


def _fallback_vertical_sample() -> VerticalInitialSample:
    return VerticalInitialSample(
        state=_fallback_vertical_state(),
        actions={
            "u_base": np.zeros(3, dtype=np.float64),
            "u_res": np.zeros(3, dtype=np.float64),
            "u_cmd": np.zeros(3, dtype=np.float64),
            "u_actual": np.zeros(3, dtype=np.float64),
            "T_actual": 0.0,
            "delta_yaw_actual": 0.0,
            "delta_pitch_actual": 0.0,
        },
        source_path="fallback",
        source_index=-1,
    )


def _dataset_files() -> list[Path]:
    override_path = os.environ.get("PIHRL_STAGE0_INITIAL_SAMPLES_PATH", "").strip()
    if override_path:
        p = Path(override_path)
        if p.is_file():
            return [p]
        if p.is_dir():
            files = list(p.glob("*.csv"))
            if files:
                return sorted(files, key=lambda x: (x.stat().st_mtime, x.name), reverse=True)

    preferred = PROJECT_ROOT / "store/datasets/stage0_initial_samples"
    legacy = PROJECT_ROOT / "store/datasets/stage1_success_samples"
    files = list(preferred.glob("*.csv"))
    if not files:
        files = list(legacy.glob("*.csv"))
    if not files:
        return []

    # Always prefer the latest sampled dataset file by mtime.
    return sorted(files, key=lambda p: (p.stat().st_mtime, p.name), reverse=True)


def _row_to_sample(row: pd.Series, source_path: Path, source_index: int) -> VerticalInitialSample:
    q_inherited = np.array([row["q0"], row["q1"], row["q2"], row["q3"]], dtype=np.float64)
    q_sanitized = _sanitize_inherited_quaternion(q_inherited)
    state = RocketState(
        position=np.array([row["x"], row["y"], row["z"]], dtype=np.float64),
        velocity=np.array([row["vx"], row["vy"], row["vz"]], dtype=np.float64),
        quaternion=q_sanitized,
        omega=np.array([row["wx"], row["wy"], row["wz"]], dtype=np.float64),
        mass=float(row["mass"]),
    )
    actions = {
        "u_base": np.array([row["u_base_T"], row["u_base_yaw"], row["u_base_pitch"]], dtype=np.float64),
        "u_res": np.array([row["u_res_T"], row["u_res_yaw"], row["u_res_pitch"]], dtype=np.float64),
        "u_cmd": np.array([row["u_cmd_T"], row["u_cmd_yaw"], row["u_cmd_pitch"]], dtype=np.float64),
        "u_actual": np.array([row["u_actual_T"], row["u_actual_yaw"], row["u_actual_pitch"]], dtype=np.float64),
        "T_actual": float(row["T_actual"]),
        "delta_yaw_actual": float(row["delta_yaw_actual"]),
        "delta_pitch_actual": float(row["delta_pitch_actual"]),
    }
    return VerticalInitialSample(
        state=state,
        actions=actions,
        source_path=str(source_path),
        source_index=int(source_index),
    )


def sample_vertical_initial_sample(seed: int | None = None, require_dataset: bool = False) -> VerticalInitialSample:
    """Sample vertical initial state and inherited action from stage1 terminal samples."""
    csv_files = _dataset_files()

    if not csv_files:
        if require_dataset:
            dataset_dir = PROJECT_ROOT / "store/datasets/stage0_initial_samples"
            raise FileNotFoundError(
                f"未找到 stage0 初始样本：{dataset_dir}。请先由 stage1 成功末端状态/动作生成样本。"
            )
        return _fallback_vertical_sample()

    selected_csv = csv_files[0]
    df = pd.read_csv(selected_csv)
    required = STATE_COLUMNS + ACTION_COLUMNS
    if any(c not in df.columns for c in required):
        if require_dataset:
            raise RuntimeError(f"样本文件字段不完整：{selected_csv}")
        return _fallback_vertical_sample()

    if df.empty:
        if require_dataset:
            raise RuntimeError(f"样本文件为空：{selected_csv}")
        return _fallback_vertical_sample()

    rng = np.random.default_rng(seed)
    row_idx = int(rng.integers(0, len(df)))
    return _row_to_sample(df.iloc[row_idx], selected_csv, row_idx)


def sample_vertical_initial_state(seed: int | None = None, require_dataset: bool = False) -> RocketState:
    """Sample vertical initial state from stage1 terminal dataset when available."""
    return sample_vertical_initial_sample(seed=seed, require_dataset=require_dataset).state
