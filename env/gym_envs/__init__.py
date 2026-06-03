# 本文件用于实现三阶段火箭 Gym 环境的公共基础类。

"""Gym env base implementation for PI-HRL rocket landing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.actuator.command_chain import command_chain_step
from env.core.action import ActuatorState, ActionTrace, PhysicalAction
from env.core.constants import PROJECT_ROOT, EnvConfig, RocketConfig, load_env_config, load_rocket_config, load_yaml
from env.core.state import RocketState
from env.dynamics.aerodynamics import aerodynamic_force_moment
from env.dynamics.atmosphere import get_atmosphere_params
from env.dynamics.quaternion import quat_to_euler
from env.dynamics.six_dof import DynamicsDebug, SixDOFDynamics
from env.guidance.base_policy import GuidanceTarget, compute_u_base
from env.reward.horizontal_reward import compute_horizontal_reward
from env.reward.vertical_reward import compute_vertical_reward
from env.sampling.initial_horizontal import sample_horizontal_initial_state
from env.sampling.initial_vertical import VerticalInitialSample, sample_vertical_initial_sample
from env.tasks import make_horizontal_task, make_vertical_task
from env.termination.failure import detect_failure
from env.termination.stage_switch import should_switch_to_vertical
from env.termination.success import horizontal_success, vertical_success


@dataclass
class StepArtifacts:
    """Cached data for logging and reporting."""

    trace: ActionTrace
    debug: DynamicsDebug
    euler_deg: np.ndarray


class BaseRocketEnv(gym.Env):
    """Common implementation for horizontal, vertical and overall envs."""

    metadata = {"render_modes": []}

    def __init__(self, env_config_path: str, require_vertical_dataset: bool = False):
        super().__init__()
        self.env_config_path = env_config_path
        self.env_raw_cfg = load_yaml(env_config_path)
        self.env_cfg: EnvConfig = load_env_config(env_config_path)
        self.rocket_cfg: RocketConfig = load_rocket_config()
        self.training_table = load_yaml("config/tables/table_07_training_eval.yaml")["training_eval"]
        self.state_action_cfg = load_yaml("config/tables/table_04_state_action.yaml")["state_action"]

        self.horizontal_task = make_horizontal_task()
        self.vertical_task = make_vertical_task()
        self.stage_mode = self.env_cfg.name
        self.active_stage = "horizontal" if self.stage_mode in {"horizontal", "overall"} else "vertical"
        self.require_vertical_dataset = require_vertical_dataset

        self.dynamics = SixDOFDynamics(self.rocket_cfg)
        self.actuator_state = ActuatorState()
        self.prev_u_actual_for_jerk = np.zeros(3, dtype=np.float64)
        self.initial_vertical_sample: VerticalInitialSample | None = None
        self.state = sample_horizontal_initial_state()
        self.initial_state_vector = self.state.to_vector().copy()
        self.time = 0.0
        self.prev_phi = 0.0
        self.rng = np.random.default_rng(0)
        self.trajectory: list[dict[str, Any]] = []
        self.last_artifacts: StepArtifacts | None = None
        success_cfg = self.env_raw_cfg.get("success_evaluation", {})
        self.success_mode = str(success_cfg.get("mode", "first_hit"))
        self.best_point_early_stop_on_rebound = bool(success_cfg.get("early_stop_on_rebound", True))
        self.best_point_rebound_ratio = float(success_cfg.get("rebound_ratio", 1.8))
        self.best_point_rebound_abs = float(success_cfg.get("rebound_abs", 1.0))
        self.best_point_rebound_patience_steps = int(success_cfg.get("rebound_patience_steps", 8))
        self.record_trajectory_until_best_point = bool(success_cfg.get("record_trajectory_until_best_point", True))
        self.best_target_metric = np.inf
        self.best_state_snapshot: RocketState | None = None
        self.best_euler_snapshot: np.ndarray | None = None
        self.best_time = 0.0
        self.best_point_rebound_count = 0
        self.best_point_stop_triggered = False
        self.episode_index = -1

        handoff_cfg = success_cfg.get("handoff_window", {})
        self.handoff_window_required_hold_steps = int(max(1, handoff_cfg.get("required_hold_steps", 1)))
        self.handoff_window_terminal_window_steps = int(
            max(
                self.handoff_window_required_hold_steps,
                handoff_cfg.get("terminal_window_steps", self.handoff_window_required_hold_steps),
            )
        )
        self.handoff_window_enable_tvc_constraints = bool(handoff_cfg.get("enable_tvc_constraints", False))
        self.handoff_window_max_omega_deg_s = float(max(0.0, handoff_cfg.get("max_omega_deg_s", 1.0e9)))
        self.handoff_window_max_tvc_rate_deg_s = float(max(0.0, handoff_cfg.get("max_tvc_rate_deg_s", 1.0e9)))
        self.handoff_window_max_tvc_jitter_deg_s2 = float(max(0.0, handoff_cfg.get("max_tvc_jitter_deg_s2", 1.0e12)))
        self.handoff_window_hold_count = 0
        self.handoff_window_success_latched = False
        self.last_handoff_window_step_ok = False
        self.last_tvc_rate_deg_s = 0.0
        self.last_tvc_jitter_deg_s2 = 0.0
        self.last_guidance_blend = 1.0
        self.last_residual_gain_scale = 1.0
        self.last_policy_total_mix = float(self.env_cfg.policy_output_total_mix)
        self.last_vertical_tvc_centering_gain = 1.0
        self.prev_stage1_tgo: float | None = None
        self.last_stage1_tgo: float | None = None
        self.last_stage1_tgo_candidates_count: int = 0
        self.last_stage1_tgo_root_selection: str = "feasible_best"

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float64)

        self.wind_inertial = np.array(self.env_cfg.wind_inertial, dtype=np.float64)
        control_cfg = self.env_raw_cfg.get("control", {})
        self.vertical_inherit_initial_action = bool(control_cfg.get("vertical_inherit_initial_action", True))
        self.vertical_force_initial_action_on_first_step = bool(
            control_cfg.get("vertical_force_initial_action_on_first_step", True)
        )
        self.initial_tvc_from_guidance = bool(control_cfg.get("initial_tvc_from_guidance", True))
        self.vertical_initial_action_pending = False

    def _make_initial_state(self) -> RocketState:
        self.initial_vertical_sample = None
        if self.stage_mode == "horizontal":
            return sample_horizontal_initial_state(int(self.rng.integers(0, 2**31 - 1)))
        if self.stage_mode == "vertical":
            sample = sample_vertical_initial_sample(
                seed=int(self.rng.integers(0, 2**31 - 1)),
                require_dataset=self.require_vertical_dataset,
            )
            self.initial_vertical_sample = sample
            return sample.state
        return sample_horizontal_initial_state(int(self.rng.integers(0, 2**31 - 1)))

    def _apply_vertical_initial_action(self) -> None:
        """Initialize actuator memory from the sampled stage1 terminal action."""
        if not self.vertical_inherit_initial_action:
            return
        if self.stage_mode != "vertical" or self.initial_vertical_sample is None:
            return
        actions = self.initial_vertical_sample.actions
        u_actual = np.asarray(actions.get("u_actual", np.zeros(3, dtype=np.float64)), dtype=np.float64).reshape(3)
        thrust = float(actions.get("T_actual", 0.0))
        yaw = float(actions.get("delta_yaw_actual", 0.0))
        pitch = float(actions.get("delta_pitch_actual", 0.0))
        clip_deg = self.env_raw_cfg.get("control", {}).get("vertical_initial_tvc_clip_deg", None)
        if clip_deg is not None:
            clip_rad = float(np.deg2rad(float(max(0.0, clip_deg))))
            yaw = float(np.clip(yaw, -clip_rad, clip_rad))
            pitch = float(np.clip(pitch, -clip_rad, clip_rad))
            delta_max = float(np.deg2rad(self.rocket_cfg.max_tvc_angle_deg))
            if delta_max > 0.0:
                u_actual[1] = float(np.clip(yaw / delta_max, -1.0, 1.0))
                u_actual[2] = float(np.clip(pitch / delta_max, -1.0, 1.0))
        self.actuator_state = ActuatorState(
            engine_on=bool(thrust > 0.0),
            thrust_actual=thrust,
            tvc_yaw_actual=yaw,
            tvc_pitch_actual=pitch,
            previous_u_actual=np.clip(u_actual, -1.0, 1.0),
        )
        self.prev_u_actual_for_jerk = np.clip(u_actual, -1.0, 1.0)

    def _trace_from_vertical_initial_sample(self) -> ActionTrace:
        """Build one-step action trace directly from sampled stage1 terminal action."""
        if self.initial_vertical_sample is None:
            raise RuntimeError("vertical initial sample is missing")
        actions = self.initial_vertical_sample.actions
        u_base = np.asarray(actions.get("u_base", np.zeros(3, dtype=np.float64)), dtype=np.float64).reshape(3)
        u_res = np.asarray(actions.get("u_res", np.zeros(3, dtype=np.float64)), dtype=np.float64).reshape(3)
        u_cmd = np.asarray(actions.get("u_cmd", np.clip(u_base + u_res, -1.0, 1.0)), dtype=np.float64).reshape(3)
        u_actual = np.asarray(actions.get("u_actual", u_cmd), dtype=np.float64).reshape(3)
        thrust = float(actions.get("T_actual", self.actuator_state.thrust_actual))
        yaw = float(actions.get("delta_yaw_actual", self.actuator_state.tvc_yaw_actual))
        pitch = float(actions.get("delta_pitch_actual", self.actuator_state.tvc_pitch_actual))
        return ActionTrace(
            u_base=u_base.copy(),
            u_res=u_res.copy(),
            u_cmd=u_cmd.copy(),
            u_actual=u_actual.copy(),
            physical=PhysicalAction(thrust=thrust, tvc_yaw_rad=yaw, tvc_pitch_rad=pitch),
            u_res_raw=u_res.copy(),
        )

    def _apply_initial_tvc_seed(self) -> None:
        """Seed initial TVC state from guidance so reset does not force zero gimbal."""
        if not self.initial_tvc_from_guidance:
            return
        if self.stage_mode == "vertical" and self.vertical_inherit_initial_action and self.initial_vertical_sample is not None:
            # Keep inherited stage1 terminal actuator memory for vertical reset.
            return

        atm = get_atmosphere_params(self.state.position[1])
        aero_pre = aerodynamic_force_moment(
            self.state.velocity,
            self.state.quaternion,
            self.state.omega,
            self.wind_inertial,
            atm.rho,
            atm.speed_of_sound,
            self.rocket_cfg,
        )
        target = self._get_target()
        u_base = compute_u_base(
            self.state,
            self.rocket_cfg,
            atm.gravity,
            aero_pre.force_inertial,
            target,
            guidance_mode=self.active_stage,
        )
        delta_max = float(np.deg2rad(self.rocket_cfg.max_tvc_angle_deg))
        yaw = float(np.clip(u_base[1], -1.0, 1.0) * delta_max)
        pitch = float(np.clip(u_base[2], -1.0, 1.0) * delta_max)
        clip_deg = self.env_raw_cfg.get("control", {}).get("initial_tvc_seed_clip_deg", None)
        if clip_deg is not None:
            clip_rad = float(np.deg2rad(max(0.0, float(clip_deg))))
            yaw = float(np.clip(yaw, -clip_rad, clip_rad))
            pitch = float(np.clip(pitch, -clip_rad, clip_rad))
        u_prev = self.actuator_state.previous_u_actual.copy()
        if delta_max > 0.0:
            u_prev[1] = float(np.clip(yaw / delta_max, -1.0, 1.0))
            u_prev[2] = float(np.clip(pitch / delta_max, -1.0, 1.0))
        self.actuator_state.tvc_yaw_actual = yaw
        self.actuator_state.tvc_pitch_actual = pitch
        self.actuator_state.previous_u_actual = np.clip(u_prev, -1.0, 1.0)
        self.prev_u_actual_for_jerk = self.actuator_state.previous_u_actual.copy()

    def _get_target(self) -> GuidanceTarget:
        task = self.horizontal_task if self.active_stage == "horizontal" else self.vertical_task
        return GuidanceTarget(position=task.target_position, velocity=task.target_velocity)

    def _normalize_obs(self, state: RocketState) -> np.ndarray:
        scales = self.state_action_cfg["normalization"]
        pos_s = float(scales["position_scale"])
        vel_s = float(scales["velocity_scale"])
        omg_s = float(scales["omega_scale"])
        m_s = float(scales["mass_scale"])
        obs = state.to_vector().astype(np.float64)
        obs[0:3] /= pos_s
        obs[3:6] /= vel_s
        obs[10:13] /= omg_s
        obs[13] /= m_s
        return obs

    def _append_log(self, reward: float, done: bool, success: bool, failure_reason: str | None, k_damp: float) -> None:
        if self.last_artifacts is None:
            return
        trace = self.last_artifacts.trace
        euler_deg = self.last_artifacts.euler_deg
        row = {
            "time": self.time,
            "x": self.state.position[0],
            "y": self.state.position[1],
            "z": self.state.position[2],
            "vx": self.state.velocity[0],
            "vy": self.state.velocity[1],
            "vz": self.state.velocity[2],
            "q0": self.state.quaternion[0],
            "q1": self.state.quaternion[1],
            "q2": self.state.quaternion[2],
            "q3": self.state.quaternion[3],
            "psi": euler_deg[0],
            "theta": euler_deg[1],
            "gamma": euler_deg[2],
            "wx": self.state.omega[0],
            "wy": self.state.omega[1],
            "wz": self.state.omega[2],
            "mass": self.state.mass,
            "u_base_T": trace.u_base[0],
            "u_base_yaw": trace.u_base[1],
            "u_base_pitch": trace.u_base[2],
            "u_res_T": trace.u_res[0],
            "u_res_yaw": trace.u_res[1],
            "u_res_pitch": trace.u_res[2],
            "u_res_raw_T": (trace.u_res_raw[0] if trace.u_res_raw is not None else trace.u_res[0]),
            "u_res_raw_yaw": (trace.u_res_raw[1] if trace.u_res_raw is not None else trace.u_res[1]),
            "u_res_raw_pitch": (trace.u_res_raw[2] if trace.u_res_raw is not None else trace.u_res[2]),
            "u_cmd_T": trace.u_cmd[0],
            "u_cmd_yaw": trace.u_cmd[1],
            "u_cmd_pitch": trace.u_cmd[2],
            "u_actual_T": trace.u_actual[0],
            "u_actual_yaw": trace.u_actual[1],
            "u_actual_pitch": trace.u_actual[2],
            "T_actual": trace.physical.thrust,
            "delta_yaw_actual": trace.physical.tvc_yaw_rad,
            "delta_pitch_actual": trace.physical.tvc_pitch_rad,
            "guidance_blend": float(self.last_guidance_blend),
            "residual_gain_schedule": float(self.last_residual_gain_scale),
            "policy_total_mix": float(self.last_policy_total_mix),
            "vertical_tvc_centering_gain": float(self.last_vertical_tvc_centering_gain),
            "stage1_tgo": (np.nan if self.last_stage1_tgo is None else float(self.last_stage1_tgo)),
            "stage1_tgo_candidates_count": int(self.last_stage1_tgo_candidates_count),
            "stage1_tgo_root_selection": str(self.last_stage1_tgo_root_selection),
            "handoff_window_step_ok": bool(self.last_handoff_window_step_ok),
            "handoff_window_hold_count": int(self.handoff_window_hold_count),
            "tvc_rate_deg_s": float(self.last_tvc_rate_deg_s),
            "tvc_jitter_deg_s2": float(self.last_tvc_jitter_deg_s2),
            "reward": reward,
            "done": done,
            "success": success,
            "failure_reason": failure_reason or "",
            "k_damp": k_damp,
        }
        self.trajectory.append(row)

    def _append_vertical_initial_action_log_row(self) -> None:
        """Log t=0 action row from sampled stage1 terminal action for vertical stage."""
        if self.stage_mode != "vertical":
            return
        if not self.vertical_inherit_initial_action:
            return
        if self.initial_vertical_sample is None:
            return

        actions = self.initial_vertical_sample.actions
        u_base = np.asarray(actions.get("u_base", np.zeros(3, dtype=np.float64)), dtype=np.float64).reshape(3)
        u_res = np.asarray(actions.get("u_res", np.zeros(3, dtype=np.float64)), dtype=np.float64).reshape(3)
        u_cmd = np.asarray(actions.get("u_cmd", np.clip(u_base + u_res, -1.0, 1.0)), dtype=np.float64).reshape(3)
        u_actual = np.asarray(actions.get("u_actual", u_cmd), dtype=np.float64).reshape(3)
        thrust = float(actions.get("T_actual", self.actuator_state.thrust_actual))
        yaw = float(actions.get("delta_yaw_actual", self.actuator_state.tvc_yaw_actual))
        pitch = float(actions.get("delta_pitch_actual", self.actuator_state.tvc_pitch_actual))
        euler_deg = np.rad2deg(quat_to_euler(self.state.quaternion))

        row = {
            "time": 0.0,
            "x": self.state.position[0],
            "y": self.state.position[1],
            "z": self.state.position[2],
            "vx": self.state.velocity[0],
            "vy": self.state.velocity[1],
            "vz": self.state.velocity[2],
            "q0": self.state.quaternion[0],
            "q1": self.state.quaternion[1],
            "q2": self.state.quaternion[2],
            "q3": self.state.quaternion[3],
            "psi": euler_deg[0],
            "theta": euler_deg[1],
            "gamma": euler_deg[2],
            "wx": self.state.omega[0],
            "wy": self.state.omega[1],
            "wz": self.state.omega[2],
            "mass": self.state.mass,
            "u_base_T": float(u_base[0]),
            "u_base_yaw": float(u_base[1]),
            "u_base_pitch": float(u_base[2]),
            "u_res_T": float(u_res[0]),
            "u_res_yaw": float(u_res[1]),
            "u_res_pitch": float(u_res[2]),
            "u_res_raw_T": float(u_res[0]),
            "u_res_raw_yaw": float(u_res[1]),
            "u_res_raw_pitch": float(u_res[2]),
            "u_cmd_T": float(u_cmd[0]),
            "u_cmd_yaw": float(u_cmd[1]),
            "u_cmd_pitch": float(u_cmd[2]),
            "u_actual_T": float(u_actual[0]),
            "u_actual_yaw": float(u_actual[1]),
            "u_actual_pitch": float(u_actual[2]),
            "T_actual": thrust,
            "delta_yaw_actual": yaw,
            "delta_pitch_actual": pitch,
            "guidance_blend": float(self.last_guidance_blend),
            "residual_gain_schedule": float(self.last_residual_gain_scale),
            "policy_total_mix": float(self.last_policy_total_mix),
            "vertical_tvc_centering_gain": float(self.last_vertical_tvc_centering_gain),
            "stage1_tgo": np.nan,
            "stage1_tgo_candidates_count": int(self.last_stage1_tgo_candidates_count),
            "stage1_tgo_root_selection": str(self.last_stage1_tgo_root_selection),
            "handoff_window_step_ok": False,
            "handoff_window_hold_count": int(self.handoff_window_hold_count),
            "tvc_rate_deg_s": float(self.last_tvc_rate_deg_s),
            "tvc_jitter_deg_s2": float(self.last_tvc_jitter_deg_s2),
            "reward": 0.0,
            "done": False,
            "success": False,
            "failure_reason": "",
            "k_damp": float(self.env_cfg.k_damp),
        }
        self.trajectory.append(row)

    def _horizontal_target_metric(self, state: RocketState, euler_deg: np.ndarray) -> float:
        """Compute weighted distance to horizontal target using full handoff constraints."""
        window = self.horizontal_task.success_window
        pos_scale = np.array(
            [
                max((float(window["x"][1]) - float(window["x"][0])) * 0.5, 1e-6),
                max((float(window["y"][1]) - float(window["y"][0])) * 0.5, 1e-6),
                max((float(window["z"][1]) - float(window["z"][0])) * 0.5, 1e-6),
            ],
            dtype=np.float64,
        )
        vel_scale = np.array(
            [
                max((float(window["vx"][1]) - float(window["vx"][0])) * 0.5, 1e-6),
                max((float(window["vy"][1]) - float(window["vy"][0])) * 0.5, 1e-6),
                max((float(window["vz"][1]) - float(window["vz"][0])) * 0.5, 1e-6),
            ],
            dtype=np.float64,
        )
        pos_err = state.position - self.horizontal_task.target_position
        vel_err = state.velocity - self.horizontal_task.target_velocity
        theta = float(np.asarray(euler_deg, dtype=np.float64)[1])
        gamma = float(np.asarray(euler_deg, dtype=np.float64)[2])
        theta_center = 0.5 * (float(window["theta_deg"][0]) + float(window["theta_deg"][1]))
        theta_scale = max((float(window["theta_deg"][1]) - float(window["theta_deg"][0])) * 0.5, 1e-6)
        gamma_scale = max(float(window["gamma_abs_deg_max"]), 1e-6)
        att_err = np.array(
            [
                (theta - theta_center) / theta_scale,
                gamma / gamma_scale,
            ],
            dtype=np.float64,
        )
        return float(np.linalg.norm(pos_err / pos_scale) + np.linalg.norm(vel_err / vel_scale) + np.linalg.norm(att_err))

    def _update_best_horizontal_snapshot(self, euler_deg: np.ndarray) -> None:
        """Update best horizontal point snapshot by target-distance metric."""
        metric = self._horizontal_target_metric(self.state, euler_deg)
        if metric < self.best_target_metric:
            self.best_target_metric = metric
            self.best_state_snapshot = self.state.copy()
            self.best_euler_snapshot = np.asarray(euler_deg, dtype=np.float64).copy()
            self.best_time = float(self.time)

    def _best_horizontal_success(self) -> bool:
        """Check window success on best horizontal snapshot."""
        if self.best_state_snapshot is None or self.best_euler_snapshot is None:
            return False
        return horizontal_success(self.best_state_snapshot, self.best_euler_snapshot, self.horizontal_task.success_window)

    def _trim_trajectory_to_best_time(self) -> None:
        """Keep trajectory rows only up to best-time when requested."""
        if not self.record_trajectory_until_best_point:
            return
        if self.best_state_snapshot is None:
            return
        if not self.trajectory:
            return
        cutoff = float(self.best_time) + 1e-9
        self.trajectory = [row for row in self.trajectory if float(row.get("time", 0.0)) <= cutoff]

    def _should_stop_best_point_search(self, current_metric: float) -> bool:
        """Early-stop best-point search when metric rebounds significantly."""
        if not self.best_point_early_stop_on_rebound:
            return False
        if not np.isfinite(current_metric) or not np.isfinite(self.best_target_metric):
            return False
        if not self._best_horizontal_success():
            self.best_point_rebound_count = 0
            return False

        threshold = max(
            float(self.best_target_metric) * float(self.best_point_rebound_ratio),
            float(self.best_target_metric) + float(self.best_point_rebound_abs),
        )
        if current_metric >= threshold:
            self.best_point_rebound_count += 1
        else:
            self.best_point_rebound_count = 0

        if self.best_point_rebound_count >= max(1, int(self.best_point_rebound_patience_steps)):
            self.best_point_stop_triggered = True
            return True
        return False

    def _scheduled_control_params(self) -> tuple[float, float, float]:
        """Episode-annealed guidance and policy-mix parameters."""
        anneal_episodes = max(int(self.env_cfg.blend_anneal_episodes), 1)
        if anneal_episodes <= 1:
            ratio = 1.0
        else:
            ratio = float(np.clip(float(self.episode_index) / float(anneal_episodes - 1), 0.0, 1.0))

        guidance_blend = float(
            np.clip(
                self.env_cfg.guidance_blend_initial
                + (self.env_cfg.guidance_blend_final - self.env_cfg.guidance_blend_initial) * ratio,
                0.0,
                1.0,
            )
        )
        residual_gain_scale = float(
            np.clip(
                self.env_cfg.residual_gain_initial
                + (self.env_cfg.residual_gain_final - self.env_cfg.residual_gain_initial) * ratio,
                0.0,
                4.0,
            )
        )
        policy_total_mix = float(
            np.clip(
                self.env_cfg.policy_total_mix_initial
                + (self.env_cfg.policy_total_mix_final - self.env_cfg.policy_total_mix_initial) * ratio,
                0.0,
                1.0,
            )
        )
        return guidance_blend, residual_gain_scale, policy_total_mix

    def _vertical_tvc_limit_deg_for_step(self) -> float | None:
        """Optional altitude-scheduled TVC limit for vertical stage.

        Supports:
        - `vertical_tvc_limit_deg`: global cap for vertical stage
        - `vertical_terminal_tvc_limit_deg`: tighter cap near touchdown
        - `vertical_terminal_tvc_limit_start_y`: blend start altitude
        - `vertical_terminal_tvc_limit_end_y`: blend end altitude (touchdown-near)
        """
        if self.active_stage != "vertical":
            return None

        control_cfg = self.env_raw_cfg.get("control", {})
        base_limit = control_cfg.get("vertical_tvc_limit_deg", None)
        term_limit = control_cfg.get("vertical_terminal_tvc_limit_deg", None)
        start_y = control_cfg.get("vertical_terminal_tvc_limit_start_y", None)
        end_y = control_cfg.get("vertical_terminal_tvc_limit_end_y", None)

        # No explicit limit configured.
        if base_limit is None and term_limit is None:
            return None

        # Static global limit only.
        if term_limit is None or start_y is None or end_y is None:
            return (None if base_limit is None else float(base_limit))

        y = float(self.state.position[1])
        term_lim = float(term_limit)
        base_lim = float(base_limit) if base_limit is not None else float(self.rocket_cfg.max_tvc_angle_deg)
        y0 = float(start_y)
        y1 = float(end_y)
        if y0 <= y1:
            # Fallback to static tighter limit for malformed schedule.
            return float(min(base_lim, term_lim))

        # Descending profile:
        # y >= y0 -> base limit
        # y <= y1 -> terminal limit
        # middle   -> linear blend
        if y >= y0:
            dyn = base_lim
        elif y <= y1:
            dyn = term_lim
        else:
            ratio = (y - y1) / (y0 - y1)
            dyn = term_lim + ratio * (base_lim - term_lim)

        if base_limit is None:
            return float(dyn)
        return float(min(base_lim, dyn))

    def _vertical_tvc_centering_gain_for_step(self) -> float:
        """Altitude-scheduled soft centering gain for vertical TVC.

        Returns gain in [min_gain, 1]:
        - gain=1 keeps nominal TVC authority.
        - gain->min_gain gradually shrinks yaw/pitch command channels toward 0.
        This is a soft shaping term (not a hard angle clamp).
        """
        if self.active_stage != "vertical":
            return 1.0

        control_cfg = self.env_raw_cfg.get("control", {})
        start_y = control_cfg.get("vertical_tvc_centering_start_y", None)
        end_y = control_cfg.get("vertical_tvc_centering_end_y", None)
        if start_y is None or end_y is None:
            return 1.0

        y0 = float(start_y)
        y1 = float(end_y)
        if y0 <= y1:
            return 1.0

        min_gain = float(np.clip(control_cfg.get("vertical_tvc_centering_min_gain", 1.0), 0.0, 1.0))
        if min_gain >= 1.0:
            return 1.0
        power = float(max(control_cfg.get("vertical_tvc_centering_power", 1.0), 1.0e-6))

        y = float(self.state.position[1])
        if y >= y0:
            alpha = 0.0
        elif y <= y1:
            alpha = 1.0
        else:
            alpha = (y0 - y) / (y0 - y1)
        alpha = float(np.clip(alpha, 0.0, 1.0) ** power)
        gain = 1.0 - alpha * (1.0 - min_gain)
        return float(np.clip(gain, min_gain, 1.0))

    def _tvc_rate_and_jitter_deg_s(
        self,
        u_prev2: np.ndarray,
        u_prev1: np.ndarray,
        u_curr: np.ndarray,
    ) -> tuple[float, float]:
        """Estimate TVC rate and rate-jerk from normalized commands."""
        dt_ctrl = max(float(self.rocket_cfg.control_dt), 1.0e-6)
        delta_max_deg = float(self.rocket_cfg.max_tvc_angle_deg)
        prev2 = np.asarray(u_prev2, dtype=np.float64)
        prev1 = np.asarray(u_prev1, dtype=np.float64)
        curr = np.asarray(u_curr, dtype=np.float64)
        rate_curr = ((curr[1:3] - prev1[1:3]) * delta_max_deg) / dt_ctrl
        rate_prev = ((prev1[1:3] - prev2[1:3]) * delta_max_deg) / dt_ctrl
        jitter = (rate_curr - rate_prev) / dt_ctrl
        tvc_rate_deg_s = float(np.max(np.abs(rate_curr)))
        tvc_jitter_deg_s2 = float(np.max(np.abs(jitter)))
        return tvc_rate_deg_s, tvc_jitter_deg_s2

    def _handoff_window_step_ok(
        self,
        *,
        state: RocketState,
        euler_deg: np.ndarray,
        tvc_rate_deg_s: float,
        tvc_jitter_deg_s2: float,
    ) -> bool:
        """Check handoff constraints at the current step."""
        if not horizontal_success(state, euler_deg, self.horizontal_task.success_window):
            return False
        omega_norm_deg_s = float(np.rad2deg(np.linalg.norm(np.asarray(state.omega, dtype=np.float64))))
        if omega_norm_deg_s > float(self.handoff_window_max_omega_deg_s):
            return False
        if self.handoff_window_enable_tvc_constraints:
            if tvc_rate_deg_s > float(self.handoff_window_max_tvc_rate_deg_s):
                return False
            if tvc_jitter_deg_s2 > float(self.handoff_window_max_tvc_jitter_deg_s2):
                return False
        return True

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Reset environment state."""
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.episode_index += 1

        self.state = self._make_initial_state()
        self.initial_state_vector = self.state.to_vector().copy()
        self.time = 0.0
        self.prev_phi = 0.0
        self.trajectory = []
        self.actuator_state = ActuatorState()
        self.prev_u_actual_for_jerk = np.zeros(3, dtype=np.float64)
        self.active_stage = "horizontal" if self.stage_mode in {"horizontal", "overall"} else "vertical"
        self._apply_vertical_initial_action()
        self._apply_initial_tvc_seed()
        self.vertical_initial_action_pending = bool(
            self.stage_mode == "vertical"
            and self.vertical_inherit_initial_action
            and self.initial_vertical_sample is not None
            and self.vertical_force_initial_action_on_first_step
        )
        self.last_artifacts = None
        self.best_target_metric = np.inf
        self.best_state_snapshot = None
        self.best_euler_snapshot = None
        self.best_time = 0.0
        self.best_point_rebound_count = 0
        self.best_point_stop_triggered = False
        self.handoff_window_hold_count = 0
        self.handoff_window_success_latched = False
        self.last_handoff_window_step_ok = False
        self.last_tvc_rate_deg_s = 0.0
        self.last_tvc_jitter_deg_s2 = 0.0
        self.last_guidance_blend = 1.0
        self.last_residual_gain_scale = 1.0
        self.last_policy_total_mix = float(self.env_cfg.policy_output_total_mix)
        self.last_vertical_tvc_centering_gain = 1.0
        self.prev_stage1_tgo = None
        self.last_stage1_tgo = None
        self.last_stage1_tgo_candidates_count = 0
        self.last_stage1_tgo_root_selection = "feasible_best"
        self._update_best_horizontal_snapshot(np.rad2deg(quat_to_euler(self.state.quaternion)))

        obs = self._normalize_obs(self.state)
        info = {
            "stage": self.active_stage,
            "initial_state_vector": self.initial_state_vector.copy(),
        }
        if self.initial_vertical_sample is not None:
            info["initial_sample_source_path"] = self.initial_vertical_sample.source_path
            info["initial_sample_source_index"] = int(self.initial_vertical_sample.source_index)
            info["initial_u_base"] = np.asarray(self.initial_vertical_sample.actions["u_base"], dtype=np.float64).copy()
            info["initial_u_res"] = np.asarray(self.initial_vertical_sample.actions["u_res"], dtype=np.float64).copy()
            info["initial_u_cmd"] = np.asarray(self.initial_vertical_sample.actions["u_cmd"], dtype=np.float64).copy()
            info["initial_u_actual"] = np.asarray(self.initial_vertical_sample.actions["u_actual"], dtype=np.float64).copy()
        self._append_vertical_initial_action_log_row()
        return obs, info

    def step(self, action: np.ndarray):
        """Step one control tick."""
        u_policy_raw = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        policy_action_scale = np.asarray(self.env_cfg.policy_action_scale, dtype=np.float64).reshape(3)
        u_policy = np.clip(u_policy_raw * policy_action_scale, -1.0, 1.0)
        prev_u_actual = self.actuator_state.previous_u_actual.copy()

        atm = get_atmosphere_params(self.state.position[1])
        aero_pre = aerodynamic_force_moment(
            self.state.velocity,
            self.state.quaternion,
            self.state.omega,
            self.wind_inertial,
            atm.rho,
            atm.speed_of_sound,
            self.rocket_cfg,
        )

        target = self._get_target()
        control_cfg = self.env_raw_cfg.get("control", {})
        guidance_debug: dict[str, Any] = {}
        stage1_tgo_root_selection = str(control_cfg.get("stage1_tgo_root_selection", "feasible_best"))
        stage1_tgo_enforce_monotone = bool(control_cfg.get("stage1_tgo_enforce_monotone", False))
        stage1_tgo_monotone_epsilon = float(control_cfg.get("stage1_tgo_monotone_epsilon", 0.0))
        stage1_tgo_max_decrease_per_step = control_cfg.get("stage1_tgo_max_decrease_per_step", None)
        if stage1_tgo_max_decrease_per_step is not None:
            stage1_tgo_max_decrease_per_step = float(stage1_tgo_max_decrease_per_step)

        u_base = compute_u_base(
            self.state,
            self.rocket_cfg,
            atm.gravity,
            aero_pre.force_inertial,
            target,
            guidance_mode=self.active_stage,
            guidance_options={
                "stage1_tgo_root_selection": stage1_tgo_root_selection,
                "stage1_tgo_prev": self.prev_stage1_tgo,
                "stage1_tgo_enforce_monotone": stage1_tgo_enforce_monotone,
                "stage1_tgo_monotone_epsilon": stage1_tgo_monotone_epsilon,
                "stage1_tgo_max_decrease_per_step": stage1_tgo_max_decrease_per_step,
            },
            guidance_debug=guidance_debug,
        )
        if self.active_stage == "horizontal":
            self.last_stage1_tgo_root_selection = stage1_tgo_root_selection
            tgo_value = guidance_debug.get("t_go", None)
            if tgo_value is not None:
                self.last_stage1_tgo = float(tgo_value)
                self.prev_stage1_tgo = float(tgo_value)
            stage1_dbg = guidance_debug.get("stage1_tgo", {})
            candidates = stage1_dbg.get("candidates", [])
            self.last_stage1_tgo_candidates_count = int(len(candidates))
        else:
            self.last_stage1_tgo = None
            self.last_stage1_tgo_candidates_count = 0
        if self.active_stage == "vertical":
            if bool(control_cfg.get("vertical_guidance_zero_tvc", False)):
                u_base = np.asarray(u_base, dtype=np.float64).copy()
                u_base[1] = 0.0
                u_base[2] = 0.0

        # Soft-prior control structure:
        # guidance_blend controls how strong guidance prior remains,
        # residual_gain_scale controls policy residual authority,
        # policy_total_mix controls interpolation to pure policy-total output.
        guidance_blend, residual_gain_scale, mix_total = self._scheduled_control_params()
        u_base_effective = np.clip(float(guidance_blend) * u_base, -1.0, 1.0)
        if self.active_stage == "vertical":
            # Vertical-only option: keep thrust guidance prior while reducing
            # guidance TVC bias so residual policy can recentre total gimbal.
            tvc_blend = float(control_cfg.get("vertical_guidance_tvc_blend", guidance_blend))
            u_base_effective = np.asarray(u_base_effective, dtype=np.float64).copy()
            u_base_effective[1] = float(np.clip(tvc_blend * float(u_base[1]), -1.0, 1.0))
            u_base_effective[2] = float(np.clip(tvc_blend * float(u_base[2]), -1.0, 1.0))
        u_residual_direct = np.clip(residual_gain_scale * u_policy, -1.0, 1.0)
        u_residual_from_total = np.clip(u_policy - u_base_effective, -1.0, 1.0)
        u_res = np.clip((1.0 - mix_total) * u_residual_direct + mix_total * u_residual_from_total, -1.0, 1.0)
        vertical_tvc_centering_gain = 1.0
        if self.active_stage == "vertical":
            # Softly recenter TVC channels with altitude, so gimbal converges
            # progressively instead of depending on terminal hard clipping.
            vertical_tvc_centering_gain = self._vertical_tvc_centering_gain_for_step()
            if vertical_tvc_centering_gain < 1.0:
                u_base_effective = np.asarray(u_base_effective, dtype=np.float64).copy()
                u_res = np.asarray(u_res, dtype=np.float64).copy()
                u_base_effective[1:3] *= float(vertical_tvc_centering_gain)
                u_res[1:3] *= float(vertical_tvc_centering_gain)
        self.last_vertical_tvc_centering_gain = float(vertical_tvc_centering_gain)
        self.last_guidance_blend = float(guidance_blend)
        self.last_residual_gain_scale = float(residual_gain_scale)
        self.last_policy_total_mix = float(mix_total)
        residual_gain_cmd = (
            (1.0 - mix_total) * np.asarray(self.env_cfg.residual_gain, dtype=np.float64)
            + mix_total * np.ones(3, dtype=np.float64)
        )
        residual_deadband_cmd = float((1.0 - mix_total) * float(self.env_cfg.residual_deadband))
        force_initial_action = bool(
            self.vertical_initial_action_pending and self.active_stage == "vertical" and self.initial_vertical_sample is not None
        )
        if force_initial_action:
            trace = self._trace_from_vertical_initial_sample()
            self.vertical_initial_action_pending = False
            self.actuator_state.engine_on = bool(trace.physical.thrust > 0.0)
            self.actuator_state.thrust_actual = float(trace.physical.thrust)
            self.actuator_state.tvc_yaw_actual = float(trace.physical.tvc_yaw_rad)
            self.actuator_state.tvc_pitch_actual = float(trace.physical.tvc_pitch_rad)
            self.actuator_state.previous_u_actual = np.asarray(trace.u_actual, dtype=np.float64).copy()
        else:
            trace, self.actuator_state = command_chain_step(
                u_base_effective,
                u_res,
                self.actuator_state,
                self.rocket_cfg,
                self.rocket_cfg.control_dt,
                tvc_ema_alpha=float(self.env_cfg.tvc_ema_alpha),
                action_rate_limit=float(self.env_cfg.action_rate_limit),
                tvc_rate_limit_deg_s=float(self.env_cfg.tvc_rate_limit_deg_s),
                tvc_hold_deadband_deg=float(self.env_cfg.tvc_hold_deadband_deg),
                tvc_sign_hysteresis_deg=float(self.env_cfg.tvc_sign_hysteresis_deg),
                tvc_min_hold_steps=int(self.env_cfg.tvc_min_hold_steps),
                tvc_angle_limit_deg=self._vertical_tvc_limit_deg_for_step(),
                residual_gain=tuple(residual_gain_cmd.tolist()),
                residual_deadband=float(residual_deadband_cmd),
            )

        debug: DynamicsDebug | None = None
        for _ in range(self.env_cfg.frame_skip):
            self.state, debug = self.dynamics.step(
                self.state,
                trace.physical,
                self.env_cfg.k_damp,
                self.env_cfg.dt,
                self.wind_inertial,
            )
            self.time += self.env_cfg.dt

        assert debug is not None
        euler_deg = np.rad2deg(quat_to_euler(self.state.quaternion))
        tvc_rate_deg_s, tvc_jitter_deg_s2 = self._tvc_rate_and_jitter_deg_s(
            self.prev_u_actual_for_jerk,
            prev_u_actual,
            trace.u_actual,
        )
        self.last_tvc_rate_deg_s = float(tvc_rate_deg_s)
        self.last_tvc_jitter_deg_s2 = float(tvc_jitter_deg_s2)

        if self.stage_mode == "overall" and self.active_stage == "horizontal":
            if should_switch_to_vertical(self.state, switch_height=60.0):
                self.active_stage = "vertical"

        if self.active_stage == "horizontal":
            self._update_best_horizontal_snapshot(euler_deg)
            current_success = horizontal_success(self.state, euler_deg, self.horizontal_task.success_window)
            handoff_step_ok = self._handoff_window_step_ok(
                state=self.state,
                euler_deg=euler_deg,
                tvc_rate_deg_s=tvc_rate_deg_s,
                tvc_jitter_deg_s2=tvc_jitter_deg_s2,
            )
            self.last_handoff_window_step_ok = bool(handoff_step_ok)
            if handoff_step_ok:
                self.handoff_window_hold_count += 1
            else:
                self.handoff_window_hold_count = 0
            if self.handoff_window_hold_count >= int(self.handoff_window_required_hold_steps):
                self.handoff_window_success_latched = True
        else:
            current_success = vertical_success(self.state, euler_deg, self.vertical_task.success_window)
            self.last_handoff_window_step_ok = False

        limits = load_yaml(self.env_config_path)["limits"]
        vertical_touchdown_y = float(self.vertical_task.success_window["y"][0])
        vertical_theta_window_deg = tuple(float(v) for v in self.vertical_task.success_window["theta_deg"])
        vertical_theta_tol_deg = float(self.env_raw_cfg.get("control", {}).get("vertical_theta_fail_tolerance_deg", 0.1))
        vertical_theta_check_below_y = self.env_raw_cfg.get("control", {}).get("vertical_theta_fail_check_below_y", 30.0)
        if vertical_theta_check_below_y is not None:
            vertical_theta_check_below_y = float(vertical_theta_check_below_y)
        raw_failure_reason = detect_failure(
            state=self.state,
            euler_deg=euler_deg,
            elapsed_time=self.time,
            max_time=float(limits["max_time"]),
            dry_mass=self.rocket_cfg.dry_mass,
            max_abs_speed=float(limits["max_abs_speed"]),
            max_abs_position=float(limits["max_abs_position"]),
            max_abs_angle_deg=float(limits["max_abs_angle_deg"]),
            stage=self.active_stage,
            vertical_touchdown_y=vertical_touchdown_y,
            vertical_theta_window_deg=vertical_theta_window_deg,
            vertical_theta_tolerance_deg=vertical_theta_tol_deg,
            vertical_theta_check_below_y=vertical_theta_check_below_y,
        )

        use_best_point_success = self.stage_mode == "horizontal" and self.success_mode == "best_point"
        use_handoff_window_success = self.stage_mode == "horizontal" and self.success_mode == "handoff_window"
        if use_best_point_success and self.active_stage == "horizontal" and raw_failure_reason is None:
            current_metric = self._horizontal_target_metric(self.state, euler_deg)
            if self._should_stop_best_point_search(current_metric):
                raw_failure_reason = "best_point_rebound_stop"

        if self.stage_mode == "overall":
            # In stitched overall mode, horizontal success is only a handoff condition.
            # Episode success must come from vertical terminal window satisfaction.
            success = bool(self.active_stage == "vertical" and current_success)
        elif use_best_point_success:
            success = self._best_horizontal_success() if raw_failure_reason is not None else False
        elif use_handoff_window_success:
            success = bool(self.handoff_window_success_latched)
        else:
            success = current_success

        failure_reason = None if success else raw_failure_reason
        terminated = bool(success or (raw_failure_reason is not None and raw_failure_reason != "timeout"))
        truncated = bool(raw_failure_reason == "timeout" and not success)
        done = bool(terminated or truncated)

        alpha_deg = np.rad2deg(debug.alpha)
        beta_deg = np.rad2deg(debug.beta)

        if self.active_stage == "horizontal":
            reward, phi = compute_horizontal_reward(
                self.state.position,
                self.state.velocity,
                self.state.quaternion,
                euler_deg,
                self.state.omega,
                alpha_deg,
                beta_deg,
                self.horizontal_task.target_position,
                self.horizontal_task.target_velocity,
                self.prev_phi,
                trace.u_actual,
                prev_u_actual,
                self.prev_u_actual_for_jerk,
                success,
                done,
                (raw_failure_reason is not None) and (not success),
            )
        else:
            reward, phi = compute_vertical_reward(
                self.state.position,
                self.state.velocity,
                self.state.quaternion,
                euler_deg,
                self.state.omega,
                alpha_deg,
                beta_deg,
                self.vertical_task.target_position,
                self.vertical_task.target_velocity,
                self.prev_phi,
                trace.u_actual,
                prev_u_actual,
                success,
                done,
                (raw_failure_reason is not None) and (not success),
            )

        self.prev_phi = phi
        self.prev_u_actual_for_jerk = prev_u_actual.copy()
        self.last_artifacts = StepArtifacts(trace=trace, debug=debug, euler_deg=euler_deg)
        self._append_log(reward, done, success, failure_reason, self.env_cfg.k_damp)
        if done and use_best_point_success:
            self._trim_trajectory_to_best_time()

        info = {
            "success": success,
            "failure_reason": failure_reason,
            "raw_failure_reason": raw_failure_reason,
            "k_damp": self.env_cfg.k_damp,
            "initial_state_vector": self.initial_state_vector.copy(),
            "u_base": trace.u_base.copy(),
            "u_policy": u_policy.copy(),
            "u_policy_raw": u_policy_raw.copy(),
            "u_res": trace.u_res.copy(),
            "u_res_raw": (trace.u_res_raw.copy() if trace.u_res_raw is not None else trace.u_res.copy()),
            "u_cmd": trace.u_cmd.copy(),
            "u_actual": trace.u_actual.copy(),
            "u_base_effective": trace.u_base.copy(),
            "u_base_guidance_raw": u_base.copy(),
            "policy_action_scale": policy_action_scale.copy(),
            "residual_gain": np.asarray(self.env_cfg.residual_gain, dtype=np.float64).copy(),
            "residual_gain_command_chain": residual_gain_cmd.copy(),
            "residual_deadband_command_chain": float(residual_deadband_cmd),
            "guidance_blend": float(guidance_blend),
            "residual_gain_schedule": float(residual_gain_scale),
            "policy_total_mix": float(mix_total),
            "policy_output_total_mix": float(mix_total),
            "stage1_tgo": (None if self.last_stage1_tgo is None else float(self.last_stage1_tgo)),
            "stage1_tgo_candidates_count": int(self.last_stage1_tgo_candidates_count),
            "stage1_tgo_root_selection": str(self.last_stage1_tgo_root_selection),
            "physical_action": {
                "thrust": trace.physical.thrust,
                "tvc_yaw_rad": trace.physical.tvc_yaw_rad,
                "tvc_pitch_rad": trace.physical.tvc_pitch_rad,
            },
            "state_vector": self.state.to_vector().copy(),
            "euler_deg": euler_deg.copy(),
            "stage": self.active_stage,
            "success_mode": self.success_mode,
            "best_time": self.best_time,
            "best_target_metric": float(self.best_target_metric),
            "best_state_vector": None if self.best_state_snapshot is None else self.best_state_snapshot.to_vector().copy(),
            "best_euler_deg": None if self.best_euler_snapshot is None else self.best_euler_snapshot.copy(),
            "best_point_rebound_count": int(self.best_point_rebound_count),
            "best_point_stop_triggered": bool(self.best_point_stop_triggered),
            "trajectory_record_cutoff_time": float(self.best_time) if (done and use_best_point_success) else None,
            "record_trajectory_until_best_point": bool(self.record_trajectory_until_best_point),
            "handoff_window_hold_count": int(self.handoff_window_hold_count),
            "handoff_window_required_hold_steps": int(self.handoff_window_required_hold_steps),
            "handoff_window_step_ok": bool(self.last_handoff_window_step_ok),
            "handoff_window_success_latched": bool(self.handoff_window_success_latched),
            "tvc_rate_deg_s": float(tvc_rate_deg_s),
            "tvc_jitter_deg_s2": float(tvc_jitter_deg_s2),
            "omega_norm_deg_s": float(np.rad2deg(np.linalg.norm(np.asarray(self.state.omega, dtype=np.float64)))),
            "episode_index": int(self.episode_index),
            "vertical_initial_action_forced": bool(force_initial_action),
        }
        return self._normalize_obs(self.state), float(reward), terminated, truncated, info

    def get_trajectory(self) -> list[dict[str, Any]]:
        """Return collected trajectory rows."""
        return list(self.trajectory)


def create_env(name: str, require_vertical_dataset: bool = False) -> BaseRocketEnv:
    """Factory for env names."""
    env_map = {
        "horizontal": "config/env/horizontal.yaml",
        "vertical": "config/env/vertical.yaml",
        "overall": "config/env/overall.yaml",
    }
    if name not in env_map:
        raise ValueError(f"Unknown env name: {name}")
    return BaseRocketEnv(env_map[name], require_vertical_dataset=require_vertical_dataset)
