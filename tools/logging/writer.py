# 本文件用于将轨迹数据写入 CSV。

"""CSV writer for trajectory logs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tools.logging.schema import TRAJECTORY_COLUMNS


def write_trajectory_csv(rows: list[dict], output_path: str | Path) -> Path:
    """Write trajectory rows into csv with fixed schema."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for col in TRAJECTORY_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[TRAJECTORY_COLUMNS]
    df.to_csv(path, index=False)
    return path
