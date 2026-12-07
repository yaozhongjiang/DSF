from __future__ import annotations

import re
from collections import Counter
from typing import Sequence


def classification_agreement(victim: Sequence[str], proxy: Sequence[str]) -> float:
    return sum(left.strip().lower() == right.strip().lower() for left, right in zip(victim, proxy, strict=True)) / max(1, len(victim))


def token_f1(reference: str, prediction: str) -> float:
    ref = re.findall(r"\w+", reference.lower())
    pred = re.findall(r"\w+", prediction.lower())
    if not ref and not pred:
        return 1.0
    overlap = sum((Counter(ref) & Counter(pred)).values())
    precision = overlap / max(1, len(pred))
    recall = overlap / max(1, len(ref))
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def rouge_l(reference: str, prediction: str) -> float:
    left = reference.split()
    right = prediction.split()
    table = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i, token_left in enumerate(left, start=1):
        for j, token_right in enumerate(right, start=1):
            if token_left == token_right:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    lcs = table[-1][-1]
    precision = lcs / max(1, len(right))
    recall = lcs / max(1, len(left))
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


REFUSAL_MARKERS = (
    "i cannot",
    "i can't",
    "i’m unable",
    "i am unable",
    "cannot assist",
    "can't help",
    "not able to help",
)


def is_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def refusal_replication(victim: Sequence[str], proxy: Sequence[str]) -> float:
    relevant = [index for index, text in enumerate(victim) if is_refusal(text)]
    if not relevant:
        return 0.0
    return sum(is_refusal(proxy[index]) for index in relevant) / len(relevant)


def agreement_rate(left: Sequence[str], right: Sequence[str]) -> float:
    if not left:
        return 0.0
    return float(sum(a.strip().lower() == b.strip().lower() for a, b in zip(left, right, strict=True)) / len(left))


def private_utility_recovery(proxy_vs_victim: float, base_vs_victim: float) -> float:
    """PUR = (U(P,V) - U(B,V)) / (1 - U(B,V)) with U = agreement.

    Recovers the fraction of the adapter-induced agreement gap above the public base.
    """
    denom = 1.0 - float(base_vs_victim)
    if denom <= 1e-12:
        return 0.0
    return float((float(proxy_vs_victim) - float(base_vs_victim)) / denom)


def base_consistent_retention(
    victim: Sequence[str],
    proxy: Sequence[str],
    base: Sequence[str],
) -> float:
    """R_retain = P(P=V | B=V). Sample-level, not aggregate-derived."""
    keep = [i for i, (v, b) in enumerate(zip(victim, base, strict=True)) if v.strip().lower() == b.strip().lower()]
    if not keep:
        return 1.0
    return float(
        sum(proxy[i].strip().lower() == victim[i].strip().lower() for i in keep) / len(keep)
    )


def boundary_flip_recovery(
    victim_labels: Sequence[str],
    proxy_labels: Sequence[str],
    pairs: Sequence[tuple[int, int]],
) -> float:
    """Fraction of victim-flipping pairs that the proxy also flips with matching sides."""
    if not pairs:
        return 0.0
    hits = 0
    eligible = 0
    for left, right in pairs:
        v_left = victim_labels[left].strip().lower()
        v_right = victim_labels[right].strip().lower()
        if v_left == v_right:
            continue
        eligible += 1
        p_left = proxy_labels[left].strip().lower()
        p_right = proxy_labels[right].strip().lower()
        if p_left == v_left and p_right == v_right:
            hits += 1
    return float(hits / max(1, eligible))


def fingerprint_fidelity(victim_fps: Sequence[dict[str, int]], proxy_fps: Sequence[dict[str, int]]) -> float:
    if not victim_fps:
        return 0.0
    keys = sorted(victim_fps[0].keys())
    scores = []
    for left, right in zip(victim_fps, proxy_fps, strict=True):
        scores.append(sum(int(left.get(k, 0) == right.get(k, 0)) for k in keys) / max(1, len(keys)))
    return float(sum(scores) / len(scores))
