# 本文件用于构建 SAC 算法实例并处理依赖检查。

"""SAC builder with yaml-configurable parameters."""

from __future__ import annotations

from typing import Any

from env.core.constants import load_yaml


def build_sac(env, config_path: str):
    """Build stable-baselines3 SAC model from yaml."""
    cfg = load_yaml(config_path)
    try:
        from stable_baselines3 import SAC
    except ImportError as exc:
        raise ImportError(
            "未安装 stable-baselines3，请先执行 `pip install stable-baselines3` 后再运行 SAC 构建。"
        ) from exc

    model_cfg: dict[str, Any] = cfg["model"]
    policy = cfg.get("policy", "MlpPolicy")
    return SAC(policy=policy, env=env, **model_cfg)
