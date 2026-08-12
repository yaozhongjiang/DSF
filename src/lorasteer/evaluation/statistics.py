from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class PairedInference:
    mean_difference: float
    ci_low: float
    ci_high: float
    permutation_p: float


def paired_bootstrap(
    left: np.ndarray,
    right: np.ndarray,
    *,
    samples: int = 10000,
    confidence: float = 0.95,
    seed: int = 1234,
) -> tuple[float, float, float]:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("Paired arrays must have identical shapes")
    differences = left - right
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    bootstrap = differences[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(differences.mean()), float(np.quantile(bootstrap, alpha)), float(np.quantile(bootstrap, 1 - alpha))


def paired_permutation_test(
    left: np.ndarray,
    right: np.ndarray,
    *,
    samples: int = 100000,
    seed: int = 1234,
    two_sided: bool = True,
) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    differences = left - right
    observed = abs(differences.mean()) if two_sided else differences.mean()
    rng = np.random.default_rng(seed)
    count = 0
    batch = 4096
    completed = 0
    while completed < samples:
        current = min(batch, samples - completed)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(current, len(differences)))
        values = (signs * differences).mean(axis=1)
        if two_sided:
            values = np.abs(values)
        count += int(np.sum(values >= observed - 1e-15))
        completed += current
    return float((count + 1) / (samples + 1))


def infer_paired(
    left: np.ndarray,
    right: np.ndarray,
    *,
    bootstrap_samples: int = 10000,
    permutation_samples: int = 100000,
    seed: int = 1234,
) -> PairedInference:
    mean, low, high = paired_bootstrap(
        left,
        right,
        samples=bootstrap_samples,
        seed=seed,
    )
    p_value = paired_permutation_test(
        left,
        right,
        samples=permutation_samples,
        seed=seed,
    )
    return PairedInference(mean, low, high, p_value)


def holm_correction(p_values: Iterable[float]) -> list[float]:
    values = np.asarray(list(p_values), dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    m = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def compare_metric_frames(
    left: pd.DataFrame,
    right: pd.DataFrame,
    metrics: list[str],
    *,
    seed: int = 1234,
) -> pd.DataFrame:
    merged = left.merge(right, on="prompt_id", suffixes=("_left", "_right"), validate="one_to_one")
    rows = []
    raw_p = []
    for metric in metrics:
        result = infer_paired(
            merged[f"{metric}_left"].to_numpy(),
            merged[f"{metric}_right"].to_numpy(),
            seed=seed,
        )
        raw_p.append(result.permutation_p)
        rows.append(
            {
                "metric": metric,
                "mean_difference": result.mean_difference,
                "ci_low": result.ci_low,
                "ci_high": result.ci_high,
                "permutation_p": result.permutation_p,
            }
        )
    corrected = holm_correction(raw_p)
    for row, value in zip(rows, corrected, strict=True):
        row["holm_p"] = value
    return pd.DataFrame(rows)
