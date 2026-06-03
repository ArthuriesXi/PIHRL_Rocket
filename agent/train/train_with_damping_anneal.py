"""CLI entrypoint for stage1 horizontal damping anneal training."""

from __future__ import annotations

import argparse
import json

from agent.pipeline.stage1_pipeline import run_stage1_anneal, run_stage1_fixed_k_until_converged


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stage1 horizontal SAC training with damping anneal.")
    parser.add_argument(
        "--mode",
        type=str,
        default="anneal",
        choices=["anneal", "fixed-k"],
        help="anneal: follow damping schedule; fixed-k: keep one k and train until stable smoke success.",
    )
    parser.add_argument("--target-k", type=float, default=None, help="Run schedule until this k_damp level (inclusive).")
    parser.add_argument("--timesteps-per-round", type=int, default=None, help="Training timesteps for each k_damp round.")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed.")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Monte Carlo episodes per round evaluation.")
    parser.add_argument("--max-attempts-per-k", type=int, default=3, help="Maximum training attempts before stopping at a k level.")
    parser.add_argument("--k-damp", type=float, default=4.0, help="Fixed k_damp when mode=fixed-k.")
    parser.add_argument("--smoke-eval-episodes", type=int, default=3, help="Smoke episodes per training iteration in mode=fixed-k.")
    parser.add_argument("--smoke-success-threshold", type=float, default=1.0, help="Smoke success-rate threshold in mode=fixed-k.")
    parser.add_argument("--stable-passes", type=int, default=3, help="Required consecutive smoke passes in mode=fixed-k.")
    parser.add_argument("--max-iters", type=int, default=30, help="Maximum training iterations in mode=fixed-k.")
    args = parser.parse_args()

    if args.mode == "fixed-k":
        result = run_stage1_fixed_k_until_converged(
            k_damp=args.k_damp,
            timesteps_per_iter=args.timesteps_per_round,
            seed=args.seed,
            smoke_eval_episodes=args.smoke_eval_episodes,
            smoke_success_threshold=args.smoke_success_threshold,
            stable_passes_required=args.stable_passes,
            max_iters=args.max_iters,
            final_eval_episodes=args.eval_episodes if args.eval_episodes is not None else 100,
            run_final_eval=True,
        )
    else:
        result = run_stage1_anneal(
            target_k=args.target_k,
            timesteps_per_round=args.timesteps_per_round,
            seed=args.seed,
            formal_eval_episodes=args.eval_episodes,
            max_attempts_per_k=args.max_attempts_per_k,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
