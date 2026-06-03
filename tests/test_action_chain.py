# 本文件用于测试动作链合成、限幅和推力变化率限制。

"""Action chain unit tests."""

import numpy as np

from env.actuator.command_chain import command_chain_step
from env.core.action import ActuatorState
from env.core.constants import load_rocket_config


def test_u_cmd_is_clipped_sum():
    cfg = load_rocket_config()
    st = ActuatorState()
    u_base = np.array([0.9, 0.8, -0.8])
    u_res = np.array([0.4, 0.5, -0.6])
    trace, st = command_chain_step(u_base, u_res, st, cfg, cfg.control_dt)
    assert np.allclose(trace.u_cmd, np.clip(u_base + u_res, -1.0, 1.0))


def test_u_actual_respects_limits():
    cfg = load_rocket_config()
    st = ActuatorState()
    trace, st = command_chain_step(np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]), st, cfg, cfg.control_dt)
    assert np.all(trace.u_actual <= 1.0 + 1e-9)
    assert np.all(trace.u_actual >= -1.0 - 1e-9)
    assert 0.0 <= trace.physical.thrust <= cfg.max_thrust
    assert abs(trace.physical.tvc_yaw_rad) <= np.deg2rad(cfg.max_tvc_angle_deg) + 1e-9
    assert abs(trace.physical.tvc_pitch_rad) <= np.deg2rad(cfg.max_tvc_angle_deg) + 1e-9


def test_thrust_rate_limit_effective():
    cfg = load_rocket_config()
    st = ActuatorState()
    _, st = command_chain_step(np.array([-1.0, 0.0, 0.0]), np.zeros(3), st, cfg, cfg.control_dt)
    prev = st.thrust_actual
    _, st = command_chain_step(np.array([1.0, 0.0, 0.0]), np.zeros(3), st, cfg, cfg.control_dt)
    delta = st.thrust_actual - prev
    assert delta <= cfg.thrust_rate * cfg.control_dt + 1e-6
