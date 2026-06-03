# 本文件用于校验轨迹 CSV 字段完整性。

"""Schema validator for trajectory logs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tools.logging.schema import TRAJECTORY_COLUMNS


def validate_trajectory_schema(data_or_path) -> tuple[bool, list[str]]:
    """Validate trajectory columns and return missing list."""
    if isinstance(data_or_path, (str, Path)):
        df = pd.read_csv(data_or_path)
    else:
        df = pd.DataFrame(data_or_path)

    missing = [c for c in TRAJECTORY_COLUMNS if c not in df.columns]
    return len(missing) == 0, missing
