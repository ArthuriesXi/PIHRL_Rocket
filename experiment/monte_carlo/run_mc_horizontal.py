"""Run Monte Carlo evaluation for the stage1/horizontal policy."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from env.core.constants import PROJECT_ROOT
from eval.evaluate_horizontal import evaluate_horizontal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "store/best/strategy_a/horizontal_strategy_a_sac.zip")
    parser.add_argument("--env-config-path", type=Path, default=PROJECT_ROOT / "store/best/strategy_a/horizontal_env_config.yaml")
    parser.add_argument("--eval-tag", type=str, default=f"horizontal_mc100_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=940000)
    parser.add_argument("--k-damp", type=float, default=None)
    args = parser.parse_args()

    summary = evaluate_horizontal(
        model_path=args.model_path,
        env_config_path=args.env_config_path,
        eval_tag=str(args.eval_tag),
        episodes=int(args.episodes),
        seed=int(args.seed),
        k_damp=args.k_damp,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
