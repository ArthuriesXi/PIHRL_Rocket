# 本文件用于管理 checkpoint 路径与保存目录。

"""Checkpoint manager helper."""

from __future__ import annotations

from pathlib import Path


class CheckpointManager:
    """Simple checkpoint path manager."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def make_path(self, name: str) -> Path:
        """Build checkpoint file path."""
        return self.root / name
