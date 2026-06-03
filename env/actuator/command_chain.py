# 本文件用于实现 u_base/u_res 到 u_actual 的完整动作链。

"""Command chain: u_base + u_res -> u_cmd -> u_actual."""

from __future__ import annotations

import numpy as np

from env.actuator.limiter import clip_scalar, rate_limit_scalar, rate_limit_vector
from env.actuator.mapper import map_u_to_target
from env.actuator.thrust_lag import thrust_first_order
from env.actuator.tvc_filter import ema_filter
from env.core.action import ActionTrace, ActuatorState, PhysicalAction
from env.core.constants import RocketConfig


def command_chain_step(
    u_base: np.ndarray,
    u_res: np.ndarray,
    actuator_state: ActuatorState,
    cfg: RocketConfig,
    dt_ctrl: float,
    tvc_ema_alpha: float = 0.35,
    action_rate_limit: float = 20.0,
    tvc_rate_limit_deg_s: float = 1.0e9,
    tvc_hold_deadband_deg: float = 0.0,
    tvc_sign_hysteresis_deg: float = 0.0,
    tvc_min_hold_steps: int = 0,
    tvc_angle_limit_deg: float | None = None,
    residual_gain: tuple[float, float, float] = (1.0, 1.0, 1.0),
    residual_deadband: float = 0.0,
) -> tuple[ActionTrace, ActuatorState]:
    """Compute action chain and update actuator state.

    Dynamics must only use returned physical action from u_actual.
    """
    u_base = np.clip(np.asarray(u_base, dtype=np.float64), -1.0, 1.0)
    u_res_raw = np.clip(np.asarray(u_res, dtype=np.float64), -1.0, 1.0)

    # Residual shaping: allow RL residual to dominate while suppressing tiny dithering.
    deadband = float(max(0.0, residual_deadband))
    if deadband > 0.0:
        u_res_shaped = np.where(np.abs(u_res_raw) < deadband, 0.0, u_res_raw)
    else:
        u_res_shaped = u_res_raw
    gain = np.asarray(residual_gain, dtype=np.float64).reshape(3)
    u_res_eff = np.clip(gain * u_res_shaped, -1.0, 1.0)

    # Keep command-chain rule: u_cmd = clip(u_base + u_res, -1, 1).
    # Here u_res denotes the effective residual after shaping.
    u_cmd = np.clip(u_base + u_res_eff, -1.0, 1.0)

    thrust_target, yaw_target, pitch_target = map_u_to_target(u_cmd, cfg)

    # Engine logic: initial thrust can be 0; once ignited, do not drop below T_min.
    if not actuator_state.engine_on:
        actuator_state.engine_on = True
        thrust_target = max(thrust_target, cfg.min_thrust)
    else:
        thrust_target = clip_scalar(thrust_target, cfg.min_thrust, cfg.max_thrust)

    thrust_after_lag = thrust_first_order(actuator_state.thrust_actual, thrust_target, dt_ctrl, tau=0.15)
    thrust_limited = rate_limit_scalar(actuator_state.thrust_actual, thrust_after_lag, cfg.thrust_rate, dt_ctrl)
    if not actuator_state.engine_on:
        thrust_limited = 0.0
    elif actuator_state.thrust_actual >= cfg.min_thrust:
        thrust_limited = max(thrust_limited, cfg.min_thrust)
    thrust_limited = clip_scalar(thrust_limited, 0.0, cfg.max_thrust)

    delta_max = np.deg2rad(cfg.max_tvc_angle_deg)
    if tvc_angle_limit_deg is None:
        delta_limit = delta_max
    else:
        delta_limit = min(delta_max, np.deg2rad(float(max(0.0, tvc_angle_limit_deg))))
    yaw_target = clip_scalar(yaw_target, -delta_limit, delta_limit)
    pitch_target = clip_scalar(pitch_target, -delta_limit, delta_limit)

    # TVC hold deadband: small target change around current gimbal angle is ignored.
    # This emulates actuator static friction/backlash and suppresses dithering.
    hold_db_rad = np.deg2rad(float(max(0.0, tvc_hold_deadband_deg)))
    if hold_db_rad > 0.0:
        if abs(yaw_target - actuator_state.tvc_yaw_actual) < hold_db_rad:
            yaw_target = float(actuator_state.tvc_yaw_actual)
        if abs(pitch_target - actuator_state.tvc_pitch_actual) < hold_db_rad:
            pitch_target = float(actuator_state.tvc_pitch_actual)

    # Avoid tiny zero-crossing chatter; a small opposite command first returns
    # the gimbal toward neutral instead of immediately changing sign.
    sign_hysteresis_rad = np.deg2rad(float(max(0.0, tvc_sign_hysteresis_deg)))
    if sign_hysteresis_rad > 0.0:
        if actuator_state.tvc_yaw_actual * yaw_target < 0.0 and abs(yaw_target) < sign_hysteresis_rad:
            yaw_target = 0.0
        if actuator_state.tvc_pitch_actual * pitch_target < 0.0 and abs(pitch_target) < sign_hysteresis_rad:
            pitch_target = 0.0

    # Minimum sign-hold time to suppress rapid left-right toggling.
    hold_steps_req = int(max(0, tvc_min_hold_steps))
    if hold_steps_req > 0:
        sign_eps = max(1.0e-9, np.deg2rad(0.02))

        def _signed(v: float) -> int:
            if v > sign_eps:
                return 1
            if v < -sign_eps:
                return -1
            return 0

        yaw_target_sign = _signed(float(yaw_target))
        pitch_target_sign = _signed(float(pitch_target))

        if (
            actuator_state.tvc_yaw_sign_latched != 0
            and yaw_target_sign != 0
            and yaw_target_sign != actuator_state.tvc_yaw_sign_latched
            and int(actuator_state.tvc_yaw_hold_count) < hold_steps_req
        ):
            yaw_target = 0.0
        if (
            actuator_state.tvc_pitch_sign_latched != 0
            and pitch_target_sign != 0
            and pitch_target_sign != actuator_state.tvc_pitch_sign_latched
            and int(actuator_state.tvc_pitch_hold_count) < hold_steps_req
        ):
            pitch_target = 0.0

    # TVC slew-rate limit (deg/s configurable at env level).
    tvc_rate_limit_rad_s = np.deg2rad(float(tvc_rate_limit_deg_s))
    if tvc_rate_limit_rad_s > 0.0 and np.isfinite(tvc_rate_limit_rad_s):
        yaw_target = rate_limit_scalar(actuator_state.tvc_yaw_actual, yaw_target, tvc_rate_limit_rad_s, dt_ctrl)
        pitch_target = rate_limit_scalar(actuator_state.tvc_pitch_actual, pitch_target, tvc_rate_limit_rad_s, dt_ctrl)

    yaw_filtered = ema_filter(actuator_state.tvc_yaw_actual, yaw_target, tvc_ema_alpha)
    pitch_filtered = ema_filter(actuator_state.tvc_pitch_actual, pitch_target, tvc_ema_alpha)

    # Optional normalized action rate limit on TVC channels only.
    # Thrust slew is handled by physical thrust_rate and lag, and should not
    # be additionally tuned via normalized vector rate limiting.
    if thrust_limited <= 0.0:
        u_t_actual = -1.0
    else:
        u_t_actual = 2.0 * (thrust_limited - cfg.min_thrust) / (cfg.max_thrust - cfg.min_thrust) - 1.0
    u_actual_pre = np.array([u_t_actual, yaw_filtered / delta_max, pitch_filtered / delta_max], dtype=np.float64)
    u_actual = u_actual_pre.copy()
    if action_rate_limit > 0.0 and np.isfinite(action_rate_limit):
        tvc_prev = actuator_state.previous_u_actual[1:3]
        tvc_next = u_actual_pre[1:3]
        tvc_limited = rate_limit_vector(tvc_prev, tvc_next, action_rate_limit, dt_ctrl)
        u_actual[1:3] = tvc_limited
    u_actual = np.clip(u_actual, -1.0, 1.0)

    physical = PhysicalAction(
        thrust=float(thrust_limited),
        tvc_yaw_rad=float(clip_scalar(yaw_filtered, -delta_limit, delta_limit)),
        tvc_pitch_rad=float(clip_scalar(pitch_filtered, -delta_limit, delta_limit)),
    )

    actuator_state.thrust_actual = physical.thrust
    actuator_state.tvc_yaw_actual = physical.tvc_yaw_rad
    actuator_state.tvc_pitch_actual = physical.tvc_pitch_rad
    actuator_state.previous_u_actual = u_actual.copy()

    if hold_steps_req > 0:
        sign_eps = max(1.0e-9, np.deg2rad(0.02))

        def _signed(v: float) -> int:
            if v > sign_eps:
                return 1
            if v < -sign_eps:
                return -1
            return 0

        def _update(sign_now: int, sign_latched: int, hold_count: int) -> tuple[int, int]:
            if sign_now == 0:
                return sign_latched, int(hold_count + 1)
            if sign_latched == 0 or sign_now == sign_latched:
                if sign_now != sign_latched:
                    return sign_now, 1
                return sign_latched, int(hold_count + 1)
            return sign_now, 1

        yaw_sign = _signed(float(physical.tvc_yaw_rad))
        pitch_sign = _signed(float(physical.tvc_pitch_rad))
        actuator_state.tvc_yaw_sign_latched, actuator_state.tvc_yaw_hold_count = _update(
            yaw_sign,
            int(actuator_state.tvc_yaw_sign_latched),
            int(actuator_state.tvc_yaw_hold_count),
        )
        actuator_state.tvc_pitch_sign_latched, actuator_state.tvc_pitch_hold_count = _update(
            pitch_sign,
            int(actuator_state.tvc_pitch_sign_latched),
            int(actuator_state.tvc_pitch_hold_count),
        )

    trace = ActionTrace(
        u_base=u_base.copy(),
        u_res=u_res_eff.copy(),
        u_cmd=u_cmd.copy(),
        u_actual=u_actual.copy(),
        physical=physical,
        u_res_raw=u_res_raw.copy(),
    )
    return trace, actuator_state
