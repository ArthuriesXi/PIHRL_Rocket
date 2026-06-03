# 本文件用于测试奖励函数的 Phi 性质与平滑惩罚行为。

"""Reward unit tests."""

import numpy as np

from env.reward.error_metric import build_error_vector, compute_phi
from env.reward.smoothness import smoothness_penalty


def test_phi_non_negative():
    e = build_error_vector(
        np.array([10.0, 100.0, 10.0]),
        np.array([2.0, -10.0, 2.0]),
        np.array([0.0, -89.0, 1.0]),
        np.array([0.1, 0.1, 0.1]),
        2.0,
        1.0,
        np.array([0.0, 20.6, 0.0]),
        np.array([0.0, -0.5, 0.0]),
    )
    phi = compute_phi(e, stage="horizontal")
    assert phi >= 0.0


def test_phi_decreases_when_closer():
    target_p = np.array([0.0, 20.6, 0.0])
    target_v = np.array([0.0, -0.5, 0.0])
    e_far = build_error_vector(
        np.array([20.0, 120.0, 20.0]),
        np.array([8.0, -20.0, 8.0]),
        np.array([0.0, -70.0, 8.0]),
        np.array([0.5, 0.5, 0.5]),
        8.0,
        8.0,
        target_p,
        target_v,
    )
    e_near = build_error_vector(
        np.array([2.0, 30.0, 2.0]),
        np.array([0.5, -2.0, 0.5]),
        np.array([0.0, -88.0, 2.0]),
        np.array([0.1, 0.1, 0.1]),
        1.0,
        1.0,
        target_p,
        target_v,
    )
    assert compute_phi(e_near, "vertical") < compute_phi(e_far, "vertical")


def test_smoothness_penalty_larger_for_jump():
    small = smoothness_penalty(np.array([0.2, 0.0, 0.0]), np.array([0.1, 0.0, 0.0]), 0.1)
    large = smoothness_penalty(np.array([1.0, 1.0, 1.0]), np.array([-1.0, -1.0, -1.0]), 0.1)
    assert large < small
