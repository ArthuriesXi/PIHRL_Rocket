# Robustness MC for overall strategy A with stronger non-overlap perturbations.

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

import env.gym_envs as gym_envs_module
from env.core.constants import PROJECT_ROOT, load_yaml
from env.core.state import RocketState
from env.dynamics.quaternion import euler_to_quat
from eval.evaluate_overall_stagewise import evaluate_stagewise


def _resolve_project_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _uniform(rng: np.random.Generator, pair: list[float]) -> float:
    return float(rng.uniform(float(pair[0]), float(pair[1])))


def _sample_union(
    rng: np.random.Generator,
    left: tuple[float, float],
    right: tuple[float, float],
) -> float:
    l_len = float(left[1] - left[0])
    r_len = float(right[1] - right[0])
    total = l_len + r_len
    if total <= 0.0:
        raise ValueError(f"Invalid union intervals: left={left}, right={right}")
    if float(rng.random()) < (l_len / total):
        return float(rng.uniform(left[0], left[1]))
    return float(rng.uniform(right[0], right[1]))


def _build_nonoverlap_sampler() -> tuple[Callable[[int | None], RocketState], dict]:
    table = load_yaml("config/tables/table_07_training_eval.yaml")["training_eval"]["horizontal"]["initial_state"]

    # Original ranges from project constraints.
    old_xz = (280.0, 320.0)
    old_vxz = (-22.0, -18.0)
    old_theta = (-82.0, -78.0)  # -90 + [8, 12]

    # 1.5x stronger disturbances requested by user.
    new_xz = (270.0, 330.0)      # 300 +/- 30
    new_vxz = (-23.0, -17.0)     # -20 +/- 3
    new_theta = (-86.0, -74.0)   # -90 + [4, 16]

    # Non-overlap parts: new \ old.
    xz_union = ((new_xz[0], old_xz[0]), (old_xz[1], new_xz[1]))
    vxz_union = ((new_vxz[0], old_vxz[0]), (old_vxz[1], new_vxz[1]))
    theta_union = ((new_theta[0], old_theta[0]), (old_theta[1], new_theta[1]))

    meta = {
        "old_ranges": {
            "x0_z0": old_xz,
            "vx0_vz0": old_vxz,
            "theta0_deg": old_theta,
        },
        "new_ranges_1p5x": {
            "x0_z0": new_xz,
            "vx0_vz0": new_vxz,
            "theta0_deg": new_theta,
        },
        "nonoverlap_used": {
            "x0_z0": [xz_union[0], xz_union[1]],
            "vx0_vz0": [vxz_union[0], vxz_union[1]],
            "theta0_deg": [theta_union[0], theta_union[1]],
        },
    }

    def _sampler(seed: int | None = None) -> RocketState:
        rng = np.random.default_rng(seed)

        x = _sample_union(rng, xz_union[0], xz_union[1])
        y = _uniform(rng, table["y0"])
        z = _sample_union(rng, xz_union[0], xz_union[1])

        vx = _sample_union(rng, vxz_union[0], vxz_union[1])
        vy = _uniform(rng, table["vy0"])
        vz = _sample_union(rng, vxz_union[0], vxz_union[1])

        psi = np.deg2rad(_uniform(rng, table["psi0_deg"]))
        theta = np.deg2rad(_sample_union(rng, theta_union[0], theta_union[1]))
        gamma = np.deg2rad(_uniform(rng, table["gamma0_deg"]))
        q = euler_to_quat(psi, theta, gamma)

        mass = _uniform(rng, table["m0"])
        omega = np.asarray(table["omega0"], dtype=np.float64)

        return RocketState(
            position=np.array([x, y, z], dtype=np.float64),
            velocity=np.array([vx, vy, vz], dtype=np.float64),
            quaternion=q,
            omega=omega,
            mass=mass,
        )

    return _sampler, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy-json-path",
        type=Path,
        default=PROJECT_ROOT / "store/best/strategy_a/overall_strategy_a.json",
    )
    parser.add_argument(
        "--eval-tag",
        type=str,
        default=f"overall_strategyA_nonoverlap_perturb1p5x_mc100_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=980000)
    parser.add_argument("--k-damp", type=float, default=1.0)
    parser.add_argument(
        "--plot-eval-tag",
        type=str,
        default="",
        help="Eval tag for aggregate touchdown-style plots. Defaults to the same tag.",
    )
    parser.add_argument(
        "--skip-aggregate-plots",
        action="store_true",
        help="Only run the source robustness evaluation; do not rerun trajectories for aggregate figures.",
    )
    args = parser.parse_args()

    strategy = json.loads(Path(args.strategy_json_path).read_text(encoding="utf-8"))
    sampler, setup_meta = _build_nonoverlap_sampler()

    original_sampler = gym_envs_module.sample_horizontal_initial_state
    gym_envs_module.sample_horizontal_initial_state = sampler
    try:
        summary = evaluate_stagewise(
            horizontal_model_path=_resolve_project_path(strategy["horizontal_model_path"]),
            vertical_model_path=_resolve_project_path(strategy["vertical_model_path"]),
            horizontal_env_config_path=_resolve_project_path(strategy["horizontal_env_config_path"]),
            vertical_env_config_path=_resolve_project_path(strategy["vertical_env_config_path"]),
            eval_tag=str(args.eval_tag),
            episodes=int(args.episodes),
            seed=int(args.seed),
            k_damp=float(args.k_damp),
        )
    finally:
        gym_envs_module.sample_horizontal_initial_state = original_sampler

    out_dir = PROJECT_ROOT / "store/eval/overall" / str(args.eval_tag)
    setup_path = out_dir / "nonoverlap_perturbation_setup.json"
    setup_payload = {
        "strategy_json_path": str(Path(args.strategy_json_path).resolve()),
        "episodes": int(args.episodes),
        "seed": int(args.seed),
        "k_damp": float(args.k_damp),
        "setup": setup_meta,
    }
    setup_path.write_text(json.dumps(setup_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_summary = None
    if not bool(args.skip_aggregate_plots):
        from experiment.monte_carlo.rerun_overall_nonoverlap_plot_touchdown import run_rerun_plot_touchdown

        plot_summary = run_rerun_plot_touchdown(
            source_eval_tag=str(args.eval_tag),
            plot_eval_tag=str(args.plot_eval_tag or args.eval_tag),
            reuse_existing=True,
        )

    result = {
        "eval_tag": str(args.eval_tag),
        "output_dir": str(out_dir),
        "success_rate": float(summary.get("success_rate", 0.0)),
        "episodes": int(args.episodes),
        "setup_path": str(setup_path),
        "metrics_path": str(out_dir / "metrics.csv"),
        "episode_metrics_path": str(out_dir / "episode_metrics.csv"),
    }
    if plot_summary is not None:
        result.update(
            {
                "plot_eval_tag": str(plot_summary["plot_eval_tag"]),
                "plot_output_dir": str(plot_summary["output_dir"]),
                "trajectory_3d_path": str(plot_summary["trajectory_3d_path"]),
                "landing_plot_path": str(plot_summary["landing_plot_path"]),
                "landing_inset_plot_path": str(plot_summary.get("landing_inset_plot_path", "")),
            }
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

