# 本文件用于读取轨迹 CSV 数据。

"""CSV reader for trajectory logs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_trajectory_csv(path: str | Path) -> pd.DataFrame:
    """Read trajectory csv."""
    return pd.read_csv(Path(path))
