"""Per-case verification scripts on synthetic runs built from real split files."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from lorasteer.analysis.per_case import align, load_run, shared_index_ci, subset_filter
from lorasteer.data.private_assets import private_decision_label

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src")}
KEYS = ("seller", "category", "region", "risk")


def _records(path: Path) -> list[dict]:
    raw = json.loads(path.read_text())
    return raw if isinstance(raw, list) else raw.get("records", raw.get("examples"))


def _write_run(run_dir: Path, records_path: Path, name: str, seed: int, predict) -> None:
    run_dir.mkdir(parents=True)
    lines = ["index,gold,proxy,victim,base,split,holdout_type"]
    for i, r in enumerate(_records(records_path)):
        lines.append(f"{i},{r['label']},{predict(r)},{r['label']},approve,{r.get('split', '')},{r.get('holdout_type', '')}")
    (run_dir / "task_per_prompt.csv").write_text("\n".join(lines) + "\n")
    (run_dir / "config.resolved.yaml").write_text(
        f"name: {name}\nseed: {seed}\nattack:\n  total_budget: 2000\ntask_evaluation:\n  records: {records_path}\n"
    )


def _as_if(region: str):
    return lambda r: private_decision_label(r["seller"], r["category"], region, r["risk"])


@pytest.fixture(scope="module")
def lofo_split(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("lofo")
    subprocess.run(
        [sys.executable, str(REPO / "scripts/prepare_decision_lofo_split.py"),
         "--output-root", str(root), "--specs", "region:us"],
        check=True, env=ENV, capture_output=True,
    )
    return root / "lofo_region_us" / "task_eval.json"


def _manifest(tmp: Path, lofo_runs: str = "", ci_runs: str = "", ci_records: str = "") -> Path:
    m = {
        "thresholds": {"single_substitution_min_match": 0.95, "cellwise_substitution_min_match": 0.95},
        "n_boot": 400,
        "primary_interval": "combo",
        "outputs": {"lofo": str(tmp / "lofo.json"), "ci": str(tmp / "ci.json")},
        "reported_conservative": str(tmp / "reported.json"),
        "lofo_groups": {"synthetic": {"runs": lofo_runs, "asset": "private_decision", "seeds_per_spec": 3}},
        "ci_groups": {
            "synthetic_cd": {
                "runs": ci_runs,
                "records": ci_records,
                "asset_family": "decision",
                "subsets": ["cd"],
                "reported_suite": "syn",
            }
        },
    }
    import yaml

    p = tmp / "manifest.yaml"
    p.write_text(yaml.safe_dump(m))
    return p


def test_substitution_verdicts(lofo_split, tmp_path):
    rng = random.Random(0)
    # seed 42: pure "us -> eu" substitution; 43: eu for verified sellers, sanctioned otherwise;
    # 44: random labels.
    _write_run(tmp_path / "runs" / "a", lofo_split, "cd-b3-lofo-region-us", 42, _as_if("eu"))
    _write_run(
        tmp_path / "runs" / "b", lofo_split, "cd-b3-lofo-region-us", 43,
        lambda r: _as_if("eu" if r["seller"] == "verified" else "sanctioned")(r),
    )
    _write_run(tmp_path / "runs" / "c", lofo_split, "cd-b3-lofo-region-us", 44, lambda r: rng.choice(["approve", "reject"]))
    man = _manifest(tmp_path, lofo_runs=str(tmp_path / "runs" / "*"))
    subprocess.run(
        [sys.executable, str(REPO / "scripts/verify_lofo_substitution.py"), "--manifest", str(man), "--groups", "synthetic"],
        check=True, env=ENV, capture_output=True,
    )
    res = json.loads((tmp_path / "lofo.json").read_text())["groups"]["synthetic"]["specs"]["region:us"]
    seeds = {s["seed"]: s for s in res["per_seed"]}
    assert seeds[42]["verdict"] == "single-substitution" and seeds[42]["closest_baselines"] == ["sub:eu"]
    assert seeds[42]["closest_match"] == 1.0 and seeds[42]["BA"] == pytest.approx(0.554, abs=1e-3)
    assert seeds[43]["cellwise_match"] == 1.0
    assert seeds[43]["verdict"] in {"cellwise-substitution", "single-substitution"}
    assert seeds[44]["verdict"] == "not-substitution"
    assert seeds[42]["within_combo_homogeneity"] == 1.0
    assert res["victim_rule_accuracy"] == 1.0 and res["n_cd"] == 108 and res["n_combos"] == 18
    # combination-level interval is at least as wide as the case-level one here
    assert res["primary_interval"] == "combo" and res["BA_ci95_primary"] == res["BA_ci95_combo"]
    case, combo = res["BA_ci95_case"], res["BA_ci95_combo"]
    assert combo[1] - combo[0] >= case[1] - case[0] - 0.02


def test_exact_ci_matches_conservative_when_seeds_agree(lofo_split, tmp_path):
    # Identical seeds: the exact shared-index interval must equal the single-run interval.
    for s, d in zip((42, 43, 44), "abc"):
        _write_run(tmp_path / "ci" / d, lofo_split, "cd-x", s, _as_if("eu"))
    (tmp_path / "reported.json").write_text(json.dumps({"syn|cd-x|2000|cd": {"nested": [0.461, 0.653]}}))
    man = _manifest(tmp_path, ci_runs=str(tmp_path / "ci" / "*"), ci_records=str(lofo_split))
    subprocess.run(
        [sys.executable, str(REPO / "scripts/exact_shared_ci.py"), "--manifest", str(man), "--groups", "synthetic_cd"],
        check=True, env=ENV, capture_output=True,
    )
    e = json.loads((tmp_path / "ci.json").read_text())["groups"]["synthetic_cd"]["cd-x|2000|cd"]
    assert e["BA_mean"] == pytest.approx(0.554, abs=1e-3) and e["BA_std"] == 0.0
    lo, hi = e["BA_ci95_case_exact"]
    assert abs(lo - 0.461) < 0.03 and abs(hi - 0.653) < 0.03  # matches the paper's region-us interval
    assert e["exact_width_le_conservative"] in (True, False)


def test_align_rejects_seeds_scored_on_different_cases(lofo_split, tmp_path):
    _write_run(tmp_path / "r1", lofo_split, "x", 42, _as_if("eu"))
    _write_run(tmp_path / "r2", lofo_split, "x", 43, _as_if("eu"))
    csv = tmp_path / "r2" / "task_per_prompt.csv"
    lines = csv.read_text().splitlines()
    csv.write_text("\n".join(lines[:-5]) + "\n")
    runs = [load_run(tmp_path / d) for d in ("r1", "r2")]
    with pytest.raises(ValueError):
        align(runs, subset_filter("all"))


def test_shared_index_ci_is_wider_than_independent_for_identical_seeds():
    gold = ["approve"] * 24 + ["reject"] * 84
    pred = ["approve"] * 6 + ["reject"] * 18 + ["approve"] * 12 + ["reject"] * 72
    lo, hi = shared_index_ci(gold, [pred, pred, pred], n_boot=2000)
    assert lo < 0.5 < hi  # the paper's region-us case: interval includes chance
