# 本文件用于实现分层标准大气参数查询。

"""Piecewise atmosphere model from table_05."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from env.core.constants import load_yaml


@dataclass
class AtmosphereResult:
    """Atmosphere parameters at altitude."""

    rho: float
    pressure: float
    temperature: float
    speed_of_sound: float
    gravity: float


@lru_cache(maxsize=1)
def _atmosphere_table() -> dict:
    return load_yaml("config/tables/table_05_atmosphere.yaml")["atmosphere"]


def get_atmosphere_params(altitude_y: float) -> AtmosphereResult:
    """Return rho, pressure, temperature, sound speed, gravity at altitude."""
    atm = _atmosphere_table()
    constants = atm["constants"]
    layers = atm["layers"]

    re = float(constants["earth_radius"]["value"])
    r_air = float(constants["gas_constant_air"]["value"])
    gamma_air = float(constants["gamma_air"]["value"])
    g0 = float(constants["g0"]["value"])

    h = max(float(altitude_y), 0.0)
    h_geo = re * h / (re + h)

    layer = layers[0]
    for idx in range(len(layers) - 1):
        if layers[idx][0] <= h < layers[idx + 1][0]:
            layer = layers[idx]
            break
        layer = layers[-1]

    hb, tb, pb, lapse = [float(v) for v in layer]
    hb_geo = re * hb / (re + hb)
    dh = h_geo - hb_geo

    if abs(lapse) > 1e-12:
        t = tb + lapse * dh
        p = pb * (tb / t) ** (g0 / (lapse * r_air))
    else:
        t = tb
        p = pb * np.exp(-g0 * dh / (r_air * tb))

    rho = p / (r_air * t)
    a = np.sqrt(gamma_air * r_air * t)
    g = g0 * (re / (re + h)) ** 2

    return AtmosphereResult(rho=float(rho), pressure=float(p), temperature=float(t), speed_of_sound=float(a), gravity=float(g))
