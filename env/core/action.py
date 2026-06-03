# 本文件用于定义动作链中的归一化动作与物理动作数据结构。

"""Action dataclasses for PI-HRL command chain."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class NormalizedAction:
    """Normalized 3-dim action in [-1, 1]."""

    values: np.ndarray

    def clipped(self) -> "NormalizedAction":
        """Return clipped normalized action."""
        return NormalizedAction(np.clip(np.asarray(self.values, dtype=np.float64), -1.0, 1.0))


@dataclass
class PhysicalAction:
    """Physical actuator command used by dynamics."""

    thrust: float
    tvc_yaw_rad: float
    tvc_pitch_rad: float


@dataclass
class ActionTrace:
    """Record u_base/u_res/u_cmd/u_actual for one control step."""

    u_base: np.ndarray
    u_res: np.ndarray
    u_cmd: np.ndarray
    u_actual: np.ndarray
    physical: PhysicalAction
    u_res_raw: np.ndarray | None = None


@dataclass
class ActuatorState:
    """Actuator internal state for lag/filter/switch logic."""

    engine_on: bool = False
    thrust_actual: float = 0.0
    tvc_yaw_actual: float = 0.0
    tvc_pitch_actual: float = 0.0
    previous_u_actual: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    tvc_yaw_sign_latched: int = 0
    tvc_pitch_sign_latched: int = 0
    tvc_yaw_hold_count: int = 0
    tvc_pitch_hold_count: int = 0
