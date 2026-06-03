# 本文件用于定义 overall 拼接阶段 Gym 环境入口。

"""Overall env entry."""

import os

from env.gym_envs import BaseRocketEnv


class OverallRocketEnv(BaseRocketEnv):
    """Overall stage env."""

    def __init__(self):
        env_cfg_path = os.environ.get("PIHRL_OVERALL_ENV_CONFIG", "").strip() or "config/env/overall.yaml"
        super().__init__(env_cfg_path)
