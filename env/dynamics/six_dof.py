# 本文件用于组合六自由度动力学各子模块并执行一步积分。

"""6-DoF rocket dynamics stepper."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env.core.action import PhysicalAction
from env.core.constants import RocketConfig
from env.core.state import RocketState
from env.dynamics.aerodynamics import aerodynamic_force_moment
from env.dynamics.atmosphere import get_atmosphere_params
from env.dynamics.damping import damping_moment
from env.dynamics.integrator import euler_step
from env.dynamics.mass_inertia import inertia_matrix
from env.dynamics.propulsion import mass_flow_rate, thrust_force_and_moment
from env.dynamics.quaternion import quat_normalize
from env.dynamics.rotational import rotational_derivatives
from env.dynamics.translational import translational_derivatives


@dataclass
class DynamicsDebug:
    """Auxiliary outputs for reward/logging."""

    alpha: float
    beta: float
    mach: float
    qbar: float
    gravity: float
    aero_force_body: np.ndarray
    aero_moment_body: np.ndarray


class SixDOFDynamics:
    """Deterministic one-step dynamics model."""

    def __init__(self, rocket_cfg: RocketConfig):
        self.cfg = rocket_cfg

    def step(
        self,
        state: RocketState,
        action: PhysicalAction,
        k_damp: float,
        dt: float,
        wind_inertial: np.ndarray,
    ) -> tuple[RocketState, DynamicsDebug]:
        """Integrate one time step with physical action."""
        atm = get_atmosphere_params(state.position[1])
        inertia = inertia_matrix(state.mass, self.cfg)

        _, f_thrust_inertial, m_thrust_body = thrust_force_and_moment(
            action.thrust,
            action.tvc_yaw_rad,
            action.tvc_pitch_rad,
            state.quaternion,
            self.cfg,
        )

        aero = aerodynamic_force_moment(
            state.velocity,
            state.quaternion,
            state.omega,
            wind_inertial,
            atm.rho,
            atm.speed_of_sound,
            self.cfg,
        )

        m_damp = damping_moment(k_damp, inertia, state.omega)

        dr_dt, dv_dt = translational_derivatives(
            state.velocity,
            f_thrust_inertial,
            aero.force_inertial,
            state.mass,
            atm.gravity,
        )

        dq_dt, domega_dt = rotational_derivatives(
            state.quaternion,
            state.omega,
            inertia,
            m_thrust_body,
            aero.moment_body,
            m_damp,
        )

        m_dot = mass_flow_rate(action.thrust, self.cfg.specific_impulse, self.cfg.g0)

        new_state = state.copy()
        new_state.position = euler_step(state.position, dr_dt, dt)
        new_state.velocity = euler_step(state.velocity, dv_dt, dt)
        new_state.quaternion = quat_normalize(euler_step(state.quaternion, dq_dt, dt))
        new_state.omega = euler_step(state.omega, domega_dt, dt)
        new_state.mass = max(state.mass + m_dot * dt, self.cfg.dry_mass)

        dbg = DynamicsDebug(
            alpha=float(aero.alpha),
            beta=float(aero.beta),
            mach=float(aero.mach),
            qbar=float(aero.dynamic_pressure),
            gravity=float(atm.gravity),
            aero_force_body=aero.force_body.copy(),
            aero_moment_body=aero.moment_body.copy(),
        )
        return new_state, dbg
