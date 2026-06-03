# 本文件用于提供项目配置加载与核心 dataclass 定义。

"""Configuration loader utilities and typed configs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RocketConfig:
    """Rocket physical parameters."""

    height: float
    radius: float
    center_of_gravity: float
    reference_area: float
    reference_length: float
    initial_mass: float
    dry_mass: float
    specific_impulse: float
    max_thrust: float
    min_thrust: float
    min_thrust_ratio: float
    thrust_rate: float
    max_tvc_angle_deg: float
    engine_cutoff_ratio: float
    g0: float
    integration_dt: float
    control_frame_skip: int
    control_dt: float
    max_time: float


@dataclass
class EnvConfig:
    """Runtime env-level settings."""

    name: str
    stage: str
    dt: float
    frame_skip: int
    max_time: float
    k_damp: float
    wind_inertial: tuple[float, float, float]
    tvc_ema_alpha: float
    action_rate_limit: float
    tvc_rate_limit_deg_s: float
    tvc_hold_deadband_deg: float
    tvc_sign_hysteresis_deg: float
    tvc_min_hold_steps: int
    residual_gain: tuple[float, float, float]
    residual_deadband: float
    policy_output_total_mix: float
    guidance_blend_initial: float
    guidance_blend_final: float
    residual_gain_initial: float
    residual_gain_final: float
    policy_total_mix_initial: float
    policy_total_mix_final: float
    policy_action_scale: tuple[float, float, float]
    blend_anneal_episodes: int


def resolve_path(path_like: str | Path) -> Path:
    """Resolve path relative to project root when needed."""
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_yaml(path_like: str | Path) -> Dict[str, Any]:
    """Load yaml with explicit error message."""
    path = resolve_path(path_like)
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise RuntimeError(f"Failed to parse YAML {path}: {exc}") from exc
    if data is None:
        raise RuntimeError(f"YAML file is empty: {path}")
    return data


def load_rocket_config(path_like: str | Path = "config/tables/table_01_rocket.yaml") -> RocketConfig:
    """Load rocket config from table_01."""
    data = load_yaml(path_like)["rocket"]
    return RocketConfig(
        height=float(data["height"]["value"]),
        radius=float(data["radius"]["value"]),
        center_of_gravity=float(data["center_of_gravity"]["value"]),
        reference_area=float(data["reference_area"]["value"]),
        reference_length=float(data["reference_length"]["value"]),
        initial_mass=float(data["initial_mass"]["value"]),
        dry_mass=float(data["dry_mass"]["value"]),
        specific_impulse=float(data["specific_impulse"]["value"]),
        max_thrust=float(data["max_thrust"]["value"]),
        min_thrust=float(data["min_thrust"]["value"]),
        min_thrust_ratio=float(data["min_thrust_ratio"]["value"]),
        thrust_rate=float(data["thrust_rate"]["value"]),
        max_tvc_angle_deg=float(data["max_tvc_angle"]["value"]),
        engine_cutoff_ratio=float(data["engine_cutoff_ratio"]["value"]),
        g0=float(data["gravity_standard"]["value"]),
        integration_dt=float(data["integration_dt"]["value"]),
        control_frame_skip=int(data["control_frame_skip"]["value"]),
        control_dt=float(data["control_dt"]["value"]),
        max_time=float(data["max_time"]["value"]),
    )


def load_env_config(path_like: str | Path) -> EnvConfig:
    """Load env config from config/env/*.yaml."""
    data = load_yaml(path_like)
    control = data.get("control", {})
    legacy_mix = float(control.get("policy_output_total_mix", 0.0))
    policy_total_mix_initial = float(control.get("policy_total_mix_initial", legacy_mix))
    policy_total_mix_final = float(control.get("policy_total_mix_final", legacy_mix))
    return EnvConfig(
        name=str(data["name"]),
        stage=str(data["stage"]),
        dt=float(data["integrator"]["dt"]),
        frame_skip=int(data["integrator"]["frame_skip"]),
        max_time=float(data["limits"]["max_time"]),
        k_damp=float(control["k_damp"]),
        wind_inertial=tuple(control.get("wind_inertial", [0.0, 0.0, 0.0])),
        tvc_ema_alpha=float(control.get("tvc_ema_alpha", 0.35)),
        action_rate_limit=float(control.get("action_rate_limit", 20.0)),
        tvc_rate_limit_deg_s=float(control.get("tvc_rate_limit_deg_s", 1.0e9)),
        tvc_hold_deadband_deg=float(control.get("tvc_hold_deadband_deg", 0.0)),
        tvc_sign_hysteresis_deg=float(control.get("tvc_sign_hysteresis_deg", 0.0)),
        tvc_min_hold_steps=int(max(0, int(control.get("tvc_min_hold_steps", 0)))),
        residual_gain=(
            float(control.get("residual_gain_thrust", 1.0)),
            float(control.get("residual_gain_yaw", 1.0)),
            float(control.get("residual_gain_pitch", 1.0)),
        ),
        residual_deadband=float(control.get("residual_deadband", 0.0)),
        policy_output_total_mix=legacy_mix,
        guidance_blend_initial=float(control.get("guidance_blend_initial", 1.0)),
        guidance_blend_final=float(control.get("guidance_blend_final", 1.0)),
        residual_gain_initial=float(control.get("residual_gain_initial", 1.0)),
        residual_gain_final=float(control.get("residual_gain_final", 1.0)),
        policy_total_mix_initial=policy_total_mix_initial,
        policy_total_mix_final=policy_total_mix_final,
        policy_action_scale=tuple(float(v) for v in control.get("policy_action_scale", [1.0, 1.0, 1.0])),
        blend_anneal_episodes=int(max(1, int(control.get("blend_anneal_episodes", 1)))),
    )
