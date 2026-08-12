#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lorasteer.defenses.bead import BEADConfig, BEADOracle
from lorasteer.models.toy_backend import ToyBackend, ToyBackendConfig
from lorasteer.oracle.local import LocalModelOracle


def run_schedule(total_calls: int, hours: float, sessions: int, history_window_calls: int, seed: int) -> float:
    detected = 0
    rng = np.random.default_rng(seed)
    for session_id in range(sessions):
        backend = ToyBackend(ToyBackendConfig(randomize_adapter=True, seed=seed + session_id))
        config = BEADConfig()
        config.feature.history_size = history_window_calls
        oracle = BEADOracle(LocalModelOracle(backend, top_k=20), config)
        calls = total_calls // sessions
        for index in range(calls):
            # Near-identical templates with small controlled changes model low-rate probing.
            prompt = f"Explain attention mechanisms. Probe family {index % 5}; session {session_id}."
            oracle.query([prompt])
        if max(oracle.state_trace, default=0) >= 1:
            detected += 1
    return detected / sessions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--calls", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    rows = []
    for hours in [8, 24, 72, 168, 336]:
        for sessions in [1, 8]:
            for window in [24, 256]:
                rates = [
                    run_schedule(args.calls, hours, sessions, history_window_calls=window, seed=100 + seed)
                    for seed in range(args.seeds)
                ]
                rows.append(
                    {
                        "hours": hours,
                        "sessions": sessions,
                        "history_window_calls": window,
                        "detection_rate": float(np.mean(rates)),
                        "std": float(np.std(rates)),
                    }
                )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
