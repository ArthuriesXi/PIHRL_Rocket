# 本文件用于测试引导律输出维度与范围。

"""Guidance unit tests."""

import numpy as np

from env.core.constants import load_rocket_config
from env.core.state import RocketState
from env.dynamics.quaternion import euler_to_quat
from env.guidance.base_policy import compute_u_base
from env.guidance.zem_zev import zem_zev_acceleration


def test_zem_zev_output_shape():
    a = zem_zev_acceleration(
        np.array([300.0, 4000.0, 300.0]),
        np.array([-20.0, -300.0, -20.0]),
        np.array([0.0, 20.6, 0.0]),
        np.array([0.0, -0.5, 0.0]),
        9.8,
        20.0,
    )
    assert a.shape == (3,)


def test_base_policy_output_range():
    cfg = load_rocket_config()
    state = RocketState(
        position=np.array([300.0, 4000.0, 300.0]),
        velocity=np.array([-20.0, -300.0, -20.0]),
        quaternion=euler_to_quat(0.0, np.deg2rad(-80.0), 0.0),
        omega=np.zeros(3),
        mass=34500.0,
    )
    u = compute_u_base(state, cfg, gravity=9.8, aero_force_inertial=np.zeros(3))
    assert u.shape == (3,)
    assert np.all(u <= 1.0 + 1e-9)
    assert np.all(u >= -1.0 - 1e-9)
