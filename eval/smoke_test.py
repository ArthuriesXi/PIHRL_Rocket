# 本文件用于执行三类环境的快速 smoke test。

"""Smoke test for horizontal/vertical/overall envs."""

from __future__ import annotations

from env.core.constants import load_yaml
from env.gym_envs.horizontal_env import HorizontalRocketEnv
from env.gym_envs.overall_env import OverallRocketEnv
from env.gym_envs.vertical_env import VerticalRocketEnv


def run_env_smoke(env, steps: int) -> bool:
    """Run random-action smoke steps on one env."""
    obs, _ = env.reset(seed=123)
    for _ in range(steps):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, _ = env.reset()
    return True


def main() -> None:
    """CLI smoke test runner."""
    cfg = load_yaml("config/eval/smoke_test.yaml")
    lo, hi = cfg.get("steps_range", [1, 3])
    steps = max(1, min(3, int(hi)))

    results = {}
    results["horizontal"] = run_env_smoke(HorizontalRocketEnv(), steps)
    results["vertical"] = run_env_smoke(VerticalRocketEnv(require_dataset=False), steps)
    results["overall"] = run_env_smoke(OverallRocketEnv(), steps)

    for k, v in results.items():
        print(f"[{k}] smoke_test={'PASS' if v else 'FAIL'}")


if __name__ == "__main__":
    main()
