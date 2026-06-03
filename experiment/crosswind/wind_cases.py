# 本文件用于定义横风实验工况读取。

"""Crosswind case helpers."""

from env.core.constants import load_yaml


def load_wind_cases() -> dict:
    """Load crosswind cases from config."""
    return load_yaml("config/eval/crosswind.yaml")
