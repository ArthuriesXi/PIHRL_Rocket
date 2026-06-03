# 本文件用于定义 horizontal 阶段 Gym 环境入口。

"""Horizontal env entry."""

import os

from env.gym_envs import BaseRocketEnv


class HorizontalRocketEnv(BaseRocketEnv):
    """Horizontal stage env."""

    def __init__(self):
        env_cfg_path = os.environ.get("PIHRL_HORIZONTAL_ENV_CONFIG", "").strip() or "config/env/horizontal.yaml"
        super().__init__(env_cfg_path)
