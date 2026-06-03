# 本文件用于实现 stage1/horizontal 初始状态采样。

"""Horizontal initial state sampler."""

from __future__ import annotations

import numpy as np

from env.core.constants import load_yaml
from env.core.state import RocketState
from env.dynamics.quaternion import euler_to_quat


def _uniform(rng: np.random.Generator, pair: list[float]) -> float:
    return float(rng.uniform(float(pair[0]), float(pair[1])))


def sample_horizontal_initial_state(seed: int | None = None) -> RocketState:
    """Sample initial state within stage1 bounds."""
    rng = np.random.default_rng(seed)
    table = load_yaml("config/tables/table_07_training_eval.yaml")["training_eval"]["horizontal"]["initial_state"]

    x = _uniform(rng, table["x0"])
    y = _uniform(rng, table["y0"])
    z = _uniform(rng, table["z0"])
    vx = _uniform(rng, table["vx0"])
    vy = _uniform(rng, table["vy0"])
    vz = _uniform(rng, table["vz0"])

    psi = np.deg2rad(_uniform(rng, table["psi0_deg"]))
    theta = np.deg2rad(_uniform(rng, table["theta0_deg"]))
    gamma = np.deg2rad(_uniform(rng, table["gamma0_deg"]))
    q = euler_to_quat(psi, theta, gamma)

    mass = _uniform(rng, table["m0"])
    omega = np.asarray(table["omega0"], dtype=np.float64)

    return RocketState(
        position=np.array([x, y, z], dtype=np.float64),
        velocity=np.array([vx, vy, vz], dtype=np.float64),
        quaternion=q,
        omega=omega,
        mass=mass,
    )
