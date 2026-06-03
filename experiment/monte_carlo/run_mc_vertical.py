"""Run Monte Carlo evaluation for the stage0/vertical policy."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from env.core.constants import PROJECT_ROOT
from eval.evaluate_vertical import evaluate_vertical


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "store/best/strategy_a/vertical_strategy_a_ppo.zip")
    parser.add_argument("--env-config-path", type=Path, default=PROJECT_ROOT / "store/best/strategy_a/vertical_env_config.yaml")
    parser.add_argument("--eval-tag", type=str, default=f"vertical_mc100_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1040000)
    parser.add_argument("--k-damp", type=float, default=None)
    parser.add_argument("--no-require-dataset", action="store_true")
    args = parser.parse_args()

    summary = evaluate_vertical(
        model_path=args.model_path,
        env_config_path=args.env_config_path,
        eval_tag=str(args.eval_tag),
        episodes=int(args.episodes),
        seed=int(args.seed),
        k_damp=args.k_damp,
        require_dataset=(not bool(args.no_require_dataset)),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
