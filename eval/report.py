# 本文件用于保存评估指标与摘要报告。

"""Evaluation report writer."""

from __future__ import annotations

import json
from pathlib import Path


def save_report(metrics: dict, save_dir: str | Path, title: str = "Evaluation Report") -> Path:
    """Save metrics.json and summary.md under store/eval."""
    root = Path(save_dir)
    root.mkdir(parents=True, exist_ok=True)

    metrics_path = root / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    summary_path = root / "summary.md"
    lines = [f"# {title}", "", "| 指标 | 数值 |", "|---|---:|"]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v} |")
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return metrics_path
