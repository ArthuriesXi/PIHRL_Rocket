# 本文件用于组合 ZEM/ZEV 引导与反解得到基础动作 u_base。

"""Base guidance policy for u_base."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import Any

from env.core.constants import RocketConfig, load_yaml
from env.core.state import RocketState
from env.dynamics.quaternion import quat_to_dcm_inertial_to_body
from env.guidance.inverse_thrust import solve_base_action_from_desired_force
from env.guidance.zem_zev import (
    solve_tgo_quartic,
    solve_tgo_stage1_nonzero_vf,
    zem_zev_acceleration,
    zem_zev_stage1_acceleration,
)


@dataclass
class GuidanceTarget:
    """Guidance terminal target."""

    position: np.ndarray
    velocity: np.ndarray


def default_guidance_target() -> GuidanceTarget:
    """Load default target from table_07 horizontal guidance target, fallback table_03."""
    training = load_yaml("config/tables/table_07_training_eval.yaml")["training_eval"]
    horizontal = training.get("horizontal", {})
    target_cfg = horizontal.get("guidance_target")
    if target_cfg is not None:
        return GuidanceTarget(
            position=np.asarray(target_cfg["position"], dtype=np.float64),
            velocity=np.asarray(target_cfg["velocity"], dtype=np.float64),
        )

    data = load_yaml("config/tables/table_03_guidance_initial_case.yaml")["guidance_initial_case"]
    return GuidanceTarget(
        position=np.asarray(data["target_position"]["value"], dtype=np.float64),
        velocity=np.asarray(data["target_velocity"]["value"], dtype=np.float64),
    )


def solve_guidance_tgo(
    position: np.ndarray,
    velocity: np.ndarray,
    target_position: np.ndarray,
    target_velocity: np.ndarray,
    gravity: float,
) -> float:
    """Solve t_go using quartic equation from guidance derivation doc."""
    r_err = np.asarray(position, dtype=np.float64) - np.asarray(target_position, dtype=np.float64)
    v_err = np.asarray(velocity, dtype=np.float64) - np.asarray(target_velocity, dtype=np.float64)
    return solve_tgo_quartic(r_err, v_err, gravity, tgo_min=0.2, tgo_max=60.0)


def _thrust_to_normalized(thrust: float, cfg: RocketConfig) -> float:
    """Map thrust in newtons to normalized thrust command."""
    t = float(np.clip(thrust, 0.0, cfg.max_thrust))
    if t <= 0.0:
        return -1.0
    return float(2.0 * (t - cfg.min_thrust) / (cfg.max_thrust - cfg.min_thrust) - 1.0)


def compute_u_base(
    state: RocketState,
    cfg: RocketConfig,
    gravity: float,
    aero_force_inertial: np.ndarray,
    target: GuidanceTarget | None = None,
    guidance_mode: str = "horizontal",
    guidance_options: dict[str, Any] | None = None,
    guidance_debug: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute base action u_base in [-1, 1]."""
    tgt = target or default_guidance_target()
    mode = str(guidance_mode).lower()
    if mode == "horizontal":
        opts = guidance_options or {}
        g_vec = np.array([0.0, -float(gravity), 0.0], dtype=np.float64)
        r_rel = np.asarray(state.position, dtype=np.float64) - np.asarray(tgt.position, dtype=np.float64)
        t_go, tgo_dbg = solve_tgo_stage1_nonzero_vf(
            r_rel=r_rel,
            velocity=state.velocity,
            target_velocity=tgt.velocity,
            g_vec=g_vec,
            mass=state.mass,
            aero_force_inertial=aero_force_inertial,
            max_thrust=cfg.max_thrust,
            min_thrust=cfg.min_thrust,
            tgo_min=0.2,
            tgo_max=60.0,
            root_selection=str(opts.get("stage1_tgo_root_selection", "feasible_best")),
            prev_tgo=(None if opts.get("stage1_tgo_prev", None) is None else float(opts.get("stage1_tgo_prev"))),
            enforce_monotone=bool(opts.get("stage1_tgo_enforce_monotone", False)),
            monotone_epsilon=float(opts.get("stage1_tgo_monotone_epsilon", 0.0)),
            max_decrease_per_step=opts.get("stage1_tgo_max_decrease_per_step", None),
            return_debug=True,
        )
        if guidance_debug is not None:
            guidance_debug.clear()
            guidance_debug["t_go"] = float(t_go)
            guidance_debug["stage1_tgo"] = dict(tgo_dbg)
        a_cmd = zem_zev_stage1_acceleration(
            position=state.position,
            velocity=state.velocity,
            target_position=tgt.position,
            target_velocity=tgt.velocity,
            g_vec=g_vec,
            t_go=t_go,
        )
    else:
        # Vertical-stage fixed-lateral target:
        # keep terminal y / vy target and set lateral targets to zero.
        dyn_target_pos = np.array(
            [0.0, tgt.position[1], 0.0],
            dtype=np.float64,
        )
        dyn_target_vel = np.array(
            [0.0, tgt.velocity[1], 0.0],
            dtype=np.float64,
        )
        t_go = solve_guidance_tgo(
            np.asarray(state.position, dtype=np.float64),
            np.asarray(state.velocity, dtype=np.float64),
            dyn_target_pos,
            dyn_target_vel,
            gravity,
        )
        a_cmd = zem_zev_acceleration(
            np.asarray(state.position, dtype=np.float64),
            np.asarray(state.velocity, dtype=np.float64),
            dyn_target_pos,
            dyn_target_vel,
            gravity,
            t_go,
        )
        if guidance_debug is not None:
            guidance_debug.clear()
            guidance_debug["t_go"] = float(t_go)
            guidance_debug["vertical_dynamic_target_position"] = dyn_target_pos.tolist()
            guidance_debug["vertical_dynamic_target_velocity"] = dyn_target_vel.tolist()
        # Keep vertical guidance structure consistent with horizontal:
        # build desired inertial thrust force and solve [u_T, u_yaw, u_pitch]
        # via inverse mapping, so TVC can participate in attitude correction.
        f_des_inertial = state.mass * a_cmd
        r_ib = quat_to_dcm_inertial_to_body(state.quaternion)
        f_des_body = r_ib @ f_des_inertial
        return solve_base_action_from_desired_force(f_des_body, cfg)

    # Follow derivation: do not apply aerodynamic inverse compensation here.
    _ = aero_force_inertial
    f_des_inertial = state.mass * a_cmd
    r_ib = quat_to_dcm_inertial_to_body(state.quaternion)
    f_des_body = r_ib @ f_des_inertial
    return solve_base_action_from_desired_force(f_des_body, cfg)
