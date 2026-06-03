"""Generate stage0 initial samples from successful stage1 terminal rollouts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import SAC

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FALLBACK))

from agent.pipeline.stage1_pipeline import _set_env_k_damp, _single_rollout
from env.core.constants import PROJECT_ROOT
from env.dynamics.quaternion import euler_to_quat, quat_normalize, quat_to_euler
from env.gym_envs.horizontal_env import HorizontalRocketEnv
from tools.plotting.trajectory_trim import trim_for_plot


STATE_COLUMNS = ["x", "y", "z", "vx", "vy", "vz", "q0", "q1", "q2", "q3", "wx", "wy", "wz", "mass"]
ACTION_COLUMNS = [
    "u_base_T",
    "u_base_yaw",
    "u_base_pitch",
    "u_res_T",
    "u_res_yaw",
    "u_res_pitch",
    "u_res_raw_T",
    "u_res_raw_yaw",
    "u_res_raw_pitch",
    "u_cmd_T",
    "u_cmd_yaw",
    "u_cmd_pitch",
    "u_actual_T",
    "u_actual_yaw",
    "u_actual_pitch",
    "T_actual",
    "delta_yaw_actual",
    "delta_pitch_actual",
]
EULER_COLUMNS = ["psi", "theta", "gamma"]


def _terminal_row_from_rollout(rollout: dict[str, Any]) -> dict[str, Any] | None:
    rows = list(rollout.get("trajectory_rows", []))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    # For stage1/horizontal plotting and stage0 handoff sampling, always
    # remove the late jump tail once the trajectory first enters handoff window.
    df = trim_for_plot(df, trim_mode="handoff_first_true")
    if df.empty:
        return dict(rows[-1])
    return dict(df.iloc[-1].to_dict())


def _sanitize_quaternion_roundtrip(q_raw: np.ndarray) -> np.ndarray:
    """Apply quat -> euler -> quat roundtrip and normalize."""
    q_in = quat_normalize(np.asarray(q_raw, dtype=np.float64).reshape(4))
    psi, theta, gamma = quat_to_euler(q_in)
    q_round = euler_to_quat(float(psi), float(theta), float(gamma))
    if float(np.dot(q_round, q_in)) < 0.0:
        q_round = -q_round
    return quat_normalize(q_round)


def generate_samples(
    *,
    model_path: Path,
    horizontal_env_config: Path,
    output_path: Path,
    k_damp: float,
    seed: int,
    episodes: int,
    max_successes: int,
    flush_every: int = 1,
) -> dict[str, Any]:
    """Roll out the horizontal policy and save successful terminal rows."""
    os.environ["PIHRL_HORIZONTAL_ENV_CONFIG"] = str(horizontal_env_config)
    env = HorizontalRocketEnv()
    _set_env_k_damp(env, float(k_damp))
    model = SAC.load(str(model_path), env=env)

    sample_rows: list[dict[str, Any]] = []
    attempted = 0
    successes = 0
    for ep in range(int(episodes)):
        attempted += 1
        ep_seed = int(seed + ep)
        rollout = _single_rollout(env, model, seed=ep_seed)
        info = rollout["info"]
        if not bool(info.get("success", False)):
            print(
                f"episode {ep + 1}/{episodes} seed={ep_seed} success=False "
                f"reason={info.get('failure_reason') or info.get('raw_failure_reason') or 'unknown'}",
                flush=True,
            )
            continue
        terminal = _terminal_row_from_rollout(rollout)
        if terminal is None:
            continue
        row = {
            "sample_id": int(successes + 1),
            "source_episode": int(ep + 1),
            "source_seed": int(ep_seed),
            "source_model_path": str(model_path),
            "source_env_config_path": str(horizontal_env_config),
            "source_k_damp": float(k_damp),
            "source_success_mode": str(info.get("success_mode", "")),
            "source_best_time": float(info.get("best_time", terminal.get("time", 0.0))),
        }
        for col in STATE_COLUMNS + EULER_COLUMNS + ACTION_COLUMNS:
            row[col] = terminal.get(col, np.nan)

        # Enforce the requested handoff convention:
        # store quaternion after quat->euler->quat normalization roundtrip.
        q_raw = np.array([row["q0"], row["q1"], row["q2"], row["q3"]], dtype=np.float64)
        q_san = _sanitize_quaternion_roundtrip(q_raw)
        psi, theta, gamma = quat_to_euler(q_san)
        row["q0"], row["q1"], row["q2"], row["q3"] = [float(v) for v in q_san]
        row["psi"], row["theta"], row["gamma"] = float(np.rad2deg(psi)), float(np.rad2deg(theta)), float(np.rad2deg(gamma))
        sample_rows.append(row)
        successes += 1
        print(f"episode {ep + 1}/{episodes} seed={ep_seed} success=True samples={successes}", flush=True)
        if flush_every > 0 and successes % int(flush_every) == 0:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(sample_rows).to_csv(output_path, index=False)
        if successes >= int(max_successes):
            break

    if not sample_rows:
        raise RuntimeError("No successful horizontal terminal samples were generated.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(sample_rows)
    df.to_csv(output_path, index=False)

    cmd_errors = []
    for ch in ("T", "yaw", "pitch"):
        cmd_errors.append(
            float(
                np.max(
                    np.abs(
                        df[f"u_cmd_{ch}"].to_numpy(dtype=np.float64)
                        - np.clip(
                            df[f"u_base_{ch}"].to_numpy(dtype=np.float64)
                            + df[f"u_res_{ch}"].to_numpy(dtype=np.float64),
                            -1.0,
                            1.0,
                        )
                    )
                )
            )
        )

    summary = {
        "output_path": str(output_path),
        "samples": int(len(df)),
        "attempted_episodes": int(attempted),
        "successes_seen": int(successes),
        "seed": int(seed),
        "episodes_limit": int(episodes),
        "k_damp": float(k_damp),
        "model_path": str(model_path),
        "horizontal_env_config": str(horizontal_env_config),
        "max_cmd_minus_clip_base_res": float(max(cmd_errors)),
        "columns": list(df.columns),
    }
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = output_path.parent / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# stage0 initial samples",
                "",
                "Samples are generated from successful stage1/horizontal terminal rollout rows.",
                "Each row stores the inherited state and action chain used to initialize stage0/vertical.",
                "",
                f"- latest_file: {output_path.name}",
                f"- samples: {len(df)}",
                f"- k_damp: {float(k_damp)}",
                f"- source_model: {model_path}",
                f"- source_env_config: {horizontal_env_config}",
            ]
        ),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--horizontal-env-config", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, default=PROJECT_ROOT / "store/datasets/stage0_initial_samples/samples.csv")
    parser.add_argument("--k-damp", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1673000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-successes", type=int, default=100)
    parser.add_argument("--flush-every", type=int, default=1)
    args = parser.parse_args()
    summary = generate_samples(
        model_path=args.model_path,
        horizontal_env_config=args.horizontal_env_config,
        output_path=args.output_path,
        k_damp=args.k_damp,
        seed=args.seed,
        episodes=args.episodes,
        max_successes=args.max_successes,
        flush_every=args.flush_every,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
