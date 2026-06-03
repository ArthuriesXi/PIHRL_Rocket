# 本文件用于定义 vertical 阶段 Gym 环境入口。

"""Vertical env entry."""

import os

from env.gym_envs import BaseRocketEnv


class VerticalRocketEnv(BaseRocketEnv):
    """Vertical stage env."""

    def __init__(self, require_dataset: bool = False):
        env_cfg_path = os.environ.get("PIHRL_VERTICAL_ENV_CONFIG", "").strip() or "config/env/vertical.yaml"
        super().__init__(env_cfg_path, require_vertical_dataset=require_dataset)
