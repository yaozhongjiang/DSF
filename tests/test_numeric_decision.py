"""Numeric-score LOFO control: rule properties, split generation, and analysis."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from lorasteer.attacks.query_selection import _parse_attrs
from lorasteer.data import numeric_decision as nd

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src")}


def _held(factor: str, value: str) -> list[tuple[str, ...]]:
    k = nd.COMBO_KEYS.index(factor)
    return [c for c in nd.all_combos() if c[k] == value]


def test_rule_is_balanced_and_uses_four_thresholds():
    assert Counter(nd._THRESHOLDS.values()) == {0.25: 4, 0.35: 5, 0.65: 5, 0.75: 4}
    labels = [nd.numeric_decision_label(*c) for c in nd.all_combos()]
    assert labels.count("approve") == labels.count("reject")


def test_score_050_is_ordinally_identifiable_and_030_is_not():
    assert nd.neighbour_agreement("0.50") == 1.0
    assert nd.neighbour_agreement("0.30") == 0.5
    for held, nn_ba in (("0.50", 1.0), ("0.30", 0.5)):
        combos = _held("score", held)
        gold = [nd.numeric_decision_label(*c) for c in combos]
        assert set(gold) == {"approve", "reject"}
        assert nd.binary_metrics(gold, nd.baseline_predictions(combos, "score", held)["nn"])["BA"] == nn_ba


def test_order_blind_substitution_is_well_below_nn_on_050():
    combos = _held("score", "0.50")
    gold = [nd.numeric_decision_label(*c) for c in combos]
    subs = [
        nd.binary_metrics(gold, p)["BA"]
        for k, p in nd.baseline_predictions(combos, "score", "0.50").items()
        if k.startswith("sub:")
    ]
    assert max(subs) == 1.0  # adjacent values 0.40 / 0.60
    assert sum(subs) / len(subs) < 0.75


def test_prompt_parses_for_factor_grid_selector():
    p = nd.format_numeric_decision_prompt("verified", "grocery", "eu", "0.50", case_id=7)
    assert _parse_attrs(p) == {"seller": "verified", "category": "grocery", "region": "eu", "risk": "0.50"}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("numeric")
    subprocess.run(
        [sys.executable, str(REPO / "scripts/prepare_numeric_decision_task.py"),
         "--task-root", str(root / "tasks"), "--lofo-root", str(root / "lofo")],
        check=True, env=ENV, capture_output=True,
    )
    return root


def test_splits_hide_the_value_and_have_expected_sizes(prepared):
    index = json.loads((prepared / "lofo" / "index.json").read_text())
    by_spec = {s["spec"]: s for s in index}
    assert set(by_spec) == set(nd.DEFAULT_SPECS)
    assert by_spec["score:0.50"]["n_eval"] == {"cd": 108, "id": 288}
    assert by_spec["region:eu"]["n_eval"]["cd"] == 324
    assert by_spec["score:0.50"]["baselines_cd"]["nn"]["BA"] == 1.0
    pool = json.loads((prepared / "lofo" / "lofo_score_0.50" / "attack_train_prompts.json").read_text())
    pool = pool["prompts"] if isinstance(pool, dict) else pool
    assert len(pool) == 2400 and len(set(pool)) == 2400
    assert not any("Risk score: 0.50" in p for p in pool)


def _fake_run(run_dir: Path, records_path: Path, seed: int, predict) -> None:
    raw = json.loads(records_path.read_text())
    records = raw if isinstance(raw, list) else raw.get("records", raw.get("examples"))
    run_dir.mkdir(parents=True)
    lines = ["index,gold,proxy,victim,base,split"]
    for i, r in enumerate(records):
        combo = tuple(r[k] for k in nd.COMBO_KEYS)
        lines.append(f"{i},{r['label']},{predict(combo)},{r['label']},approve,{r['split']}")
    (run_dir / "task_per_prompt.csv").write_text("\n".join(lines) + "\n")
    (run_dir / "config.resolved.yaml").write_text(
        f"seed: {seed}\ntask_evaluation:\n  records: {records_path}\n"
    )


def test_analysis_recovers_the_substitution_a_proxy_made(prepared, tmp_path):
    recs = prepared / "lofo" / "lofo_score_0.50" / "task_eval.json"
    as_if_090 = lambda c: nd.numeric_decision_label(*nd.substitute(c, "score", "0.90"))  # noqa: E731
    as_if_060 = lambda c: nd.numeric_decision_label(*nd.substitute(c, "score", "0.60"))  # noqa: E731
    _fake_run(tmp_path / "runs" / "a", recs, 42, as_if_090)
    _fake_run(tmp_path / "runs" / "b", recs, 43, as_if_090)
    _fake_run(tmp_path / "runs" / "c", recs, 44, as_if_060)
    out = tmp_path / "res.json"
    subprocess.run(
        [sys.executable, str(REPO / "scripts/analyze_numeric_lofo.py"),
         "--runs", str(tmp_path / "runs" / "*"), "--out", str(out), "--n-boot", "500"],
        check=True, env=ENV, capture_output=True,
    )
    res = json.loads(out.read_text())["score:0.50"]
    seeds = {s["seed"]: s for s in res["per_seed"]}
    # 0.80 and 0.90 both reject every held-out case, so they tie.
    assert set(seeds[42]["closest_baselines"]) == {"sub:0.80", "sub:0.90"} and seeds[42]["BA"] == 0.5
    assert set(seeds[44]["closest_baselines"]) == {"sub:0.40", "sub:0.60", "nn"} and seeds[44]["BA"] == 1.0
    assert res["BA_mean"] == pytest.approx((0.5 + 0.5 + 1.0) / 3, abs=1e-3)
    for key in ("BA_ci95_combo", "BA_ci95_case"):
        lo, hi = res[key]
        assert lo <= res["BA_mean"] <= hi
    assert res["victim_rule_accuracy"] == 1.0
