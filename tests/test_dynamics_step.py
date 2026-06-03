# 本文件用于测试环境 step 基本可运行性与状态约束。

"""Dynamics step unit tests."""

import numpy as np

from env.gym_envs.horizontal_env import HorizontalRocketEnv


def test_env_step_runs_and_state_shape():
    env = HorizontalRocketEnv()
    obs, _ = env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert obs.shape == (14,)


def test_quaternion_stays_normalized_and_mass_bounded():
    env = HorizontalRocketEnv()
    obs, _ = env.reset(seed=2)
    for _ in range(3):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        q = info["state_vector"][6:10]
        m = info["state_vector"][13]
        assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-3)
        assert m >= env.rocket_cfg.dry_mass - 1e-6
        if terminated or truncated:
            break
