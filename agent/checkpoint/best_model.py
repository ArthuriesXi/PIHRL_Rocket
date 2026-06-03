# 本文件用于定义最佳模型复制逻辑占位。

"""Best model helper."""

from pathlib import Path
import shutil


def copy_best_model(src: Path, dst: Path) -> None:
    """Copy best model artifact."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
