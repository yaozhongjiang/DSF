from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def aggregate_runs(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for metrics_path in root.glob("*/metrics.json"):
        run_dir = metrics_path.parent
        if not (run_dir / "DONE.json").exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config_path = run_dir / "config.resolved.yaml"
        row = {"run_id": run_dir.name, **metrics, "config_path": str(config_path)}
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame.to_csv(root / "aggregate.csv", index=False)
    return frame
