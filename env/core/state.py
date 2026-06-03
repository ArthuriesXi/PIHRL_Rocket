# 本文件用于定义火箭状态数据结构及向量互转逻辑。

"""State dataclass for PI-HRL rocket landing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import numpy as np


STATE_SIZE = 14


@dataclass
class RocketState:
    """Container of 6-DoF rocket state in fixed order."""

    position: np.ndarray
    velocity: np.ndarray
    quaternion: np.ndarray
    omega: np.ndarray
    mass: float

    def to_vector(self) -> np.ndarray:
        """Convert state to 14-dim vector."""
        vec = np.zeros(STATE_SIZE, dtype=np.float64)
        vec[0:3] = self.position
        vec[3:6] = self.velocity
        vec[6:10] = self.quaternion
        vec[10:13] = self.omega
        vec[13] = self.mass
        return vec

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> "RocketState":
        """Build state from 14-dim vector."""
        if vector.shape[0] != STATE_SIZE:
            raise ValueError(f"State vector length must be {STATE_SIZE}, got {vector.shape[0]}.")
        return cls(
            position=np.asarray(vector[0:3], dtype=np.float64),
            velocity=np.asarray(vector[3:6], dtype=np.float64),
            quaternion=np.asarray(vector[6:10], dtype=np.float64),
            omega=np.asarray(vector[10:13], dtype=np.float64),
            mass=float(vector[13]),
        )

    def copy(self) -> "RocketState":
        """Deep copy state."""
        return RocketState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            quaternion=self.quaternion.copy(),
            omega=self.omega.copy(),
            mass=float(self.mass),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize as plain dict for logging."""
        return {
            "x": float(self.position[0]),
            "y": float(self.position[1]),
            "z": float(self.position[2]),
            "vx": float(self.velocity[0]),
            "vy": float(self.velocity[1]),
            "vz": float(self.velocity[2]),
            "q0": float(self.quaternion[0]),
            "q1": float(self.quaternion[1]),
            "q2": float(self.quaternion[2]),
            "q3": float(self.quaternion[3]),
            "wx": float(self.omega[0]),
            "wy": float(self.omega[1]),
            "wz": float(self.omega[2]),
            "mass": float(self.mass),
        }
