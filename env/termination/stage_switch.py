# 本文件用于定义 overall 阶段切换触发条件。

"""Stage switch logic for overall mode."""

from __future__ import annotations

from env.core.state import RocketState


def should_switch_to_vertical(state: RocketState, switch_height: float = 60.0) -> bool:
    """Switch when altitude reaches handoff region."""
    return float(state.position[1]) <= float(switch_height)
