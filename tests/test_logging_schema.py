# 本文件用于测试 trajectory 日志字段 schema 完整性。

"""Logging schema unit tests."""

from tools.logging.schema import TRAJECTORY_COLUMNS
from tools.logging.validator import validate_trajectory_schema


def test_trajectory_schema_complete():
    row = {c: 0 for c in TRAJECTORY_COLUMNS}
    ok, missing = validate_trajectory_schema([row])
    assert ok
    assert missing == []
