# 本文件用于定义 checkpoint 元数据结构。

"""Checkpoint metadata dataclass."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CheckpointMetadata:
    """Metadata fields required by AGENTS rules."""

    episode: int
    reward: float
    success_rate: float
    config_path: str
    seed: int
    model_path: str
    k_damp: float
