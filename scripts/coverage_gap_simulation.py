#!/usr/bin/env python3
"""How much of a private rule's input space does a natural-query attacker leave uncovered?

Reviewer question: the decision asset's 864-combination schema fits inside the
2,000-query budget, so its coverage gaps were constructed. This script estimates,
for an attacker that samples B queries from a task distribution (rather than
enumerating a schema it would have to know), the expected share of *rule cells*
(combinations of the factors the rule reads) that no query reaches, and the
probability mass those cells carry.

Under independent sampling, a cell with probability p is missed with probability
(1-p)^B, so E[#uncovered] = sum_c (1-p_c)^B exactly (no Monte Carlo needed). A
Monte Carlo pass checks the formula.

Query distributions: each field's values follow a Zipf law with exponent s
(s=0 is uniform; s=1 and 1.5 are increasingly skewed, as for real categorical
traffic where e.g. a sanctioned region is rare). Fields are independent, which
favours the attacker: correlated traffic concentrates mass and leaves more cells
empty.

Schemas
  * decision  : the paper's asset; the rule reads seller(2) x category(3) x region(3) x risk(3)
                = 54 cells; amount(4) and channel(4) are rule-irrelevant.
  * wider     : the same rule shape with realistic value counts: 2 x 12 x 30 x 5 = 3,600 cells.
  * wide-k    : a rule reading k fields with 6 values each (k = 4, 5, 6).

Usage: python scripts/coverage_gap_simulation.py --out-json results/coverage_gap.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

BUDGETS = (500, 2_000, 10_000, 100_000)
EXPONENTS = (0.0, 1.0, 1.5)
SCHEMAS = {
    "decision (2x3x3x3)": (2, 3, 3, 3),
    "wider (2x12x30x5)": (2, 12, 30, 5),
    "4 fields x 6": (6,) * 4,
    "5 fields x 6": (6,) * 5,
    "6 fields x 6": (6,) * 6,
}


def zipf(m: int, s: float) -> np.ndarray:
    w = 1.0 / np.arange(1, m + 1) ** s
    return w / w.sum()


def cell_probs(sizes, s) -> np.ndarray:
    p = np.array([1.0])
    for m in sizes:
        p = np.outer(p, zipf(m, s)).ravel()
    return p


def expected_gap(p: np.ndarray, B: int) -> tuple[float, float]:
    miss = np.exp(B * np.log1p(-p))          # (1-p)^B, numerically stable
    return float(miss.mean()), float((miss * p).sum())   # share of cells, expected uncovered mass


def monte_carlo(p: np.ndarray, B: int, reps: int, rng) -> float:
    hits = rng.multinomial(B, p, size=reps)
    return float((hits == 0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--mc-reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for name, sizes in SCHEMAS.items():
        for s in EXPONENTS:
            p = cell_probs(sizes, s)
            for B in BUDGETS:
                share, mass = expected_gap(p, B)
                row = {"schema": name, "cells": int(p.size), "zipf_s": s, "B": B,
                       "uncovered_cells": share, "uncovered_mass": mass,
                       "min_cell_p": float(p.min())}
                if p.size <= 5_000 and B <= 10_000:
                    row["mc_uncovered_cells"] = monte_carlo(p, B, args.mc_reps, rng)
                rows.append(row)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rows, indent=2))
    print(f"{'schema':22s} {'cells':>7s} {'s':>4s} " + " ".join(f"B={b:>7,}" for b in BUDGETS))
    for name in SCHEMAS:
        for s in EXPONENTS:
            sel = [r for r in rows if r["schema"] == name and r["zipf_s"] == s]
            cells = " ".join(f"{100*r['uncovered_cells']:6.1f}%/{100*r['uncovered_mass']:.2f}" for r in sel)
            print(f"{name:22s} {sel[0]['cells']:7d} {s:4.1f} {cells}")
    worst = max(abs(r["uncovered_cells"] - r["mc_uncovered_cells"]) for r in rows if "mc_uncovered_cells" in r)
    print(f"\nmax |analytic - Monte Carlo| share of uncovered cells: {worst:.4f}")


if __name__ == "__main__":
    main()
