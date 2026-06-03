# 本文件用于实现 ZEM/ZEV 引导加速度计算。

"""ZEM/ZEV guidance acceleration law."""

from __future__ import annotations

import numpy as np
from typing import Any


def solve_tgo_quartic(
    position_error: np.ndarray,
    velocity_error: np.ndarray,
    gravity: float,
    tgo_min: float = 0.2,
    tgo_max: float = 60.0,
) -> float:
    """Solve free-final-time t_go from depressed quartic in guidance derivation."""
    r = np.asarray(position_error, dtype=np.float64).reshape(3)
    v = np.asarray(velocity_error, dtype=np.float64).reshape(3)
    g2 = float(gravity) * float(gravity)

    coeffs = np.asarray(
        [
            g2,
            0.0,
            -4.0 * float(np.dot(v, v)),
            -24.0 * float(np.dot(r, v)),
            -36.0 * float(np.dot(r, r)),
        ],
        dtype=np.float64,
    )
    roots = np.roots(coeffs)
    positive_real = [float(np.real(rt)) for rt in roots if abs(float(np.imag(rt))) <= 1e-8 and float(np.real(rt)) > 0.0]

    if positive_real:
        t_go = max(positive_real)
    else:
        # Conservative fallback when quartic has no positive real root.
        dy = max(float(abs(r[1])), 1.0)
        vy = max(float(abs(v[1])), 1.0)
        t_go = dy / vy

    lo = max(float(tgo_min), 1e-3)
    hi = max(float(tgo_max), lo)
    return float(np.clip(t_go, lo, hi))


def solve_tgo_stage1_nonzero_vf(
    r_rel: np.ndarray,
    velocity: np.ndarray,
    target_velocity: np.ndarray,
    g_vec: np.ndarray,
    mass: float,
    aero_force_inertial: np.ndarray,
    max_thrust: float,
    min_thrust: float,
    tgo_min: float = 0.2,
    tgo_max: float = 60.0,
    root_selection: str = "feasible_best",
    prev_tgo: float | None = None,
    enforce_monotone: bool = False,
    monotone_epsilon: float = 0.0,
    max_decrease_per_step: float | None = None,
    return_debug: bool = False,
) -> float | tuple[float, dict[str, Any]]:
    """Solve stage1 free-final-time t_go with non-zero terminal velocity."""
    r_rel = np.asarray(r_rel, dtype=np.float64).reshape(3)
    v = np.asarray(velocity, dtype=np.float64).reshape(3)
    vf = np.asarray(target_velocity, dtype=np.float64).reshape(3)
    g_vec = np.asarray(g_vec, dtype=np.float64).reshape(3)
    f_aero_i = np.asarray(aero_force_inertial, dtype=np.float64).reshape(3)

    g = float(np.linalg.norm(g_vec))
    r2 = float(np.dot(r_rel, r_rel))
    v2 = float(np.dot(v, v))
    vf2 = float(np.dot(vf, vf))
    v_vf = float(np.dot(v, vf))
    r_v_sum = float(np.dot(r_rel, v + vf))

    coeffs = np.asarray(
        [
            g * g,
            0.0,
            -4.0 * (v2 + vf2 + v_vf),
            -24.0 * r_v_sum,
            -36.0 * r2,
        ],
        dtype=np.float64,
    )
    roots = np.roots(coeffs)
    candidates = [
        float(np.real(rt))
        for rt in roots
        if abs(float(np.imag(rt))) <= 1e-8 and float(np.real(rt)) > float(tgo_min)
    ]

    debug: dict[str, Any] = {
        "roots": [complex(rt) for rt in roots],
        "candidates": [float(v) for v in candidates],
        "root_selection": str(root_selection),
        "prev_tgo": (None if prev_tgo is None else float(prev_tgo)),
        "enforce_monotone": bool(enforce_monotone),
    }

    if not candidates:
        avg_down_speed = max(1.0, -0.5 * float(v[1] + vf[1]))
        fallback = max(float(r_rel[1]), 1.0) / avg_down_speed
        tgo_raw = float(np.clip(fallback, 0.5, tgo_max))
        debug["fallback_used"] = True
        debug["tgo_raw"] = float(tgo_raw)
    else:
        debug["fallback_used"] = False

        selection = str(root_selection).strip().lower()
        if selection in {"smallest_positive", "small_root", "min_positive"}:
            tgo_raw = min(candidates)
        elif selection in {"largest_positive", "large_root", "max_positive"}:
            tgo_raw = max(candidates)
        elif selection in {"closest_previous", "track_previous"} and prev_tgo is not None:
            prev = float(prev_tgo)
            tgo_raw = min(candidates, key=lambda v: abs(float(v) - prev))
        else:
            best_tgo = candidates[0]
            best_score = np.inf
            for tgo in candidates:
                zem = -r_rel - v * tgo - 0.5 * g_vec * (tgo * tgo)
                zev = vf - (v + g_vec * tgo)
                a_cmd = 6.0 * zem / (tgo * tgo) - 2.0 * zev / tgo
                f_req = float(mass) * a_cmd - f_aero_i
                fmag = float(np.linalg.norm(f_req))

                penalty = 0.0
                if fmag > float(max_thrust):
                    penalty += 100.0 * (fmag - float(max_thrust)) / max(float(max_thrust), 1e-9)
                if 0.0 < fmag < float(min_thrust):
                    penalty += 10.0 * (float(min_thrust) - fmag) / max(float(min_thrust), 1e-9)

                score = penalty + 1e-6 * fmag + 1e-3 * tgo
                if score < best_score:
                    best_score = score
                    best_tgo = tgo
            tgo_raw = float(best_tgo)
            debug["feasible_best_score"] = float(best_score)

    tgo = float(np.clip(tgo_raw, tgo_min, tgo_max))
    debug["tgo_clipped"] = float(tgo)

    if enforce_monotone and prev_tgo is not None:
        prev = float(prev_tgo)
        eps = max(float(monotone_epsilon), 0.0)
        upper = max(float(tgo_min), prev - eps)
        tgo = min(tgo, upper)

        if max_decrease_per_step is not None:
            max_drop = float(max(max_decrease_per_step, 0.0))
            lower = max(float(tgo_min), prev - max_drop)
            tgo = max(tgo, lower)

        tgo = float(np.clip(tgo, tgo_min, tgo_max))
        debug["tgo_after_monotone"] = float(tgo)
        debug["monotone_upper"] = float(upper)
        debug["monotone_max_decrease_per_step"] = (
            None if max_decrease_per_step is None else float(max(max_decrease_per_step, 0.0))
        )

    if return_debug:
        return tgo, debug
    return tgo


def zem_zev_stage1_acceleration(
    position: np.ndarray,
    velocity: np.ndarray,
    target_position: np.ndarray,
    target_velocity: np.ndarray,
    g_vec: np.ndarray,
    t_go: float,
) -> np.ndarray:
    """Compute stage1 acceleration for non-zero terminal velocity target."""
    t = max(float(t_go), 0.1)
    r = np.asarray(position, dtype=np.float64).reshape(3)
    v = np.asarray(velocity, dtype=np.float64).reshape(3)
    rf = np.asarray(target_position, dtype=np.float64).reshape(3)
    vf = np.asarray(target_velocity, dtype=np.float64).reshape(3)
    g = np.asarray(g_vec, dtype=np.float64).reshape(3)

    zem = rf - (r + v * t + 0.5 * g * t * t)
    zev = vf - (v + g * t)
    return 6.0 * zem / (t * t) - 2.0 * zev / t


def zem_zev_acceleration(
    position: np.ndarray,
    velocity: np.ndarray,
    target_position: np.ndarray,
    target_velocity: np.ndarray,
    gravity: float,
    t_go: float,
) -> np.ndarray:
    """Compute ZEM/ZEV command acceleration."""
    t = max(float(t_go), 0.1)
    r = np.asarray(position, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)
    rf = np.asarray(target_position, dtype=np.float64)
    vf = np.asarray(target_velocity, dtype=np.float64)
    g_vec = np.array([0.0, -float(gravity), 0.0], dtype=np.float64)
    return -6.0 * (r - rf) / (t * t) - 4.0 * (v - vf) / t - g_vec
