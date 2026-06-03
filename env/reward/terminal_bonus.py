# 本文件用于实现终端奖励与失败惩罚计算。

"""Terminal bonus and penalty term."""

from __future__ import annotations


def terminal_reward(success: bool, done: bool, failure: bool, phi_terminal: float, r_success: float, r_fail: float, lambda_terminal: float) -> float:
    """Compute terminal term according to configured formula."""
    if success:
        return float(r_success)
    if done and failure:
        return -float(r_fail) - float(lambda_terminal) * float(phi_terminal)
    return 0.0
