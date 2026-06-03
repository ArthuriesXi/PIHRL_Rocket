# 本文件用于测试阶段成功窗口和滚转约束失败判定。

"""Termination unit tests."""

import numpy as np

from env.core.state import RocketState
from env.termination.failure import detect_failure
from env.termination.success import horizontal_success, vertical_success


def _state(x, y, z, vx, vy, vz, m=30000.0):
    return RocketState(
        position=np.array([x, y, z], dtype=np.float64),
        velocity=np.array([vx, vy, vz], dtype=np.float64),
        quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        omega=np.zeros(3, dtype=np.float64),
        mass=m,
    )


def test_horizontal_window_success():
    window = {
        "x": [-5.0, 5.0],
        "z": [-5.0, 5.0],
        "vx": [-1.0, 1.0],
        "vz": [-1.0, 1.0],
        "theta_deg": [-93.0, -87.0],
        "gamma_abs_deg_max": 10.0,
        "y": [50.0, 60.0],
        "vy": [-30.0, -20.0],
    }
    s = _state(0.0, 55.0, 0.0, 0.0, -25.0, 0.0)
    euler = np.array([0.0, -90.0, 0.0])
    assert horizontal_success(s, euler, window)


def test_vertical_window_success():
    window = {
        "y": [20.6, 21.6],
        "vy": [-1.0, 0.0],
        "x": [-5.0, 5.0],
        "z": [-5.0, 5.0],
        "vx": [-1.0, 1.0],
        "vz": [-1.0, 1.0],
        "theta_deg": [-93.0, -87.0],
        "gamma_abs_deg_max": 10.0,
    }
    s = _state(0.0, 21.0, 0.0, 0.0, -0.5, 0.0)
    euler = np.array([0.0, -90.0, 0.0])
    assert vertical_success(s, euler, window)


def test_vertical_window_requires_lateral_states():
    window = {
        "y": [20.6, 21.6],
        "vy": [-1.0, 0.0],
        "x": [-5.0, 5.0],
        "z": [-5.0, 5.0],
        "vx": [-1.0, 1.0],
        "vz": [-1.0, 1.0],
        "theta_deg": [-93.0, -87.0],
        "gamma_abs_deg_max": 10.0,
    }
    s = _state(20.0, 21.0, -20.0, 5.0, -0.3, -5.0)
    euler = np.array([0.0, -90.0, 0.0])
    assert not vertical_success(s, euler, window)


def test_roll_limit_failure_reason():
    s = _state(0.0, 100.0, 0.0, 0.0, -10.0, 0.0)
    euler = np.array([0.0, -90.0, 11.0])
    reason = detect_failure(
        s,
        euler,
        elapsed_time=1.0,
        max_time=80.0,
        dry_mass=25600.0,
        max_abs_speed=800.0,
        max_abs_position=10000.0,
        max_abs_angle_deg=120.0,
    )
    assert reason == "roll_angle_limit"


def test_vertical_reverse_flight_failure_reason():
    s = _state(0.0, 30.0, 0.0, 0.0, 0.2, 0.0)
    euler = np.array([0.0, -90.0, 0.0])
    reason = detect_failure(
        s,
        euler,
        elapsed_time=1.0,
        max_time=80.0,
        dry_mass=25600.0,
        max_abs_speed=800.0,
        max_abs_position=10000.0,
        max_abs_angle_deg=120.0,
        stage="vertical",
        vertical_touchdown_y=20.6,
    )
    assert reason == "vertical_reverse_flight"


def test_vertical_touchdown_floor_failure_reason():
    s = _state(0.0, 20.5, 0.0, 0.0, -1.0, 0.0)
    euler = np.array([0.0, -90.0, 0.0])
    reason = detect_failure(
        s,
        euler,
        elapsed_time=1.0,
        max_time=80.0,
        dry_mass=25600.0,
        max_abs_speed=800.0,
        max_abs_position=10000.0,
        max_abs_angle_deg=120.0,
        stage="vertical",
        vertical_touchdown_y=20.6,
    )
    assert reason == "touchdown_floor_violation"


def test_vertical_theta_window_failure_reason():
    s = _state(0.0, 30.0, 0.0, 0.0, -2.0, 0.0)
    euler = np.array([0.0, -84.0, 0.0])
    reason = detect_failure(
        s,
        euler,
        elapsed_time=1.0,
        max_time=80.0,
        dry_mass=25600.0,
        max_abs_speed=800.0,
        max_abs_position=10000.0,
        max_abs_angle_deg=120.0,
        stage="vertical",
        vertical_touchdown_y=20.6,
        vertical_theta_window_deg=(-93.0, -87.0),
    )
    assert reason == "vertical_theta_window_violation"


def test_vertical_theta_window_tolerance_allows_small_margin():
    s = _state(0.0, 30.0, 0.0, 0.0, -2.0, 0.0)
    euler = np.array([0.0, -86.95, 0.0])
    reason = detect_failure(
        s,
        euler,
        elapsed_time=1.0,
        max_time=80.0,
        dry_mass=25600.0,
        max_abs_speed=800.0,
        max_abs_position=10000.0,
        max_abs_angle_deg=120.0,
        stage="vertical",
        vertical_touchdown_y=20.6,
        vertical_theta_window_deg=(-93.0, -87.0),
        vertical_theta_tolerance_deg=0.1,
    )
    assert reason is None


def test_vertical_theta_window_check_only_near_ground():
    s = _state(0.0, 50.0, 0.0, 0.0, -10.0, 0.0)
    euler = np.array([0.0, -84.0, 0.0])
    reason = detect_failure(
        s,
        euler,
        elapsed_time=1.0,
        max_time=80.0,
        dry_mass=25600.0,
        max_abs_speed=800.0,
        max_abs_position=10000.0,
        max_abs_angle_deg=120.0,
        stage="vertical",
        vertical_touchdown_y=20.6,
        vertical_theta_window_deg=(-93.0, -87.0),
        vertical_theta_tolerance_deg=0.1,
        vertical_theta_check_below_y=30.0,
    )
    assert reason is None
