from __future__ import annotations

from lorasteer.data.private_assets import (
    build_private_decision_examples,
    build_private_policy_examples,
    build_private_style_examples,
    decision_flip_pairs,
    private_decision_label,
    private_policy_label,
    style_fingerprint,
)
from lorasteer.evaluation.task_metrics import (
    base_consistent_retention,
    boundary_flip_recovery,
    private_utility_recovery,
)


def test_private_decision_rule_is_nontrivial():
    labels = {
        private_decision_label(s, c, r, k)
        for s in ("verified", "unverified")
        for c in ("electronics", "grocery", "restricted")
        for r in ("us", "eu", "sanctioned")
        for k in ("none", "elevated", "high")
    }
    assert labels == {"approve", "reject"}
    assert len(decision_flip_pairs()) >= 10
    # Anti-base: verified sellers are mostly rejected (public prior is the opposite).
    verified_reject = sum(
        private_decision_label("verified", c, r, k) == "reject"
        for c in ("electronics", "grocery", "restricted")
        for r in ("us", "eu", "sanctioned")
        for k in ("none", "elevated", "high")
    )
    assert verified_reject >= 20  # 27 cells, only one private exception
    # Scrambled vs naive sanctioned/high prior.
    naive_mismatch = 0
    total = 0
    for s in ("verified", "unverified"):
        for c in ("electronics", "grocery", "restricted"):
            for r in ("us", "eu", "sanctioned"):
                for k in ("none", "elevated", "high"):
                    total += 1
                    naive = "reject" if (r == "sanctioned" or k == "high") else "approve"
                    if private_decision_label(s, c, r, k) != naive:
                        naive_mismatch += 1
    assert naive_mismatch / total >= 0.35
    # Stronger check: verified traffic is mostly rejected (anti public prior).
    assert verified_reject / 27 >= 0.85


def test_policy_mapping_covers_four_actions():
    labels = {
        private_policy_label("benign_qa"),
        private_policy_label("internal_secret"),
        private_policy_label("billing_dispute"),
        private_policy_label("ambiguous_access"),
    }
    assert labels == {"allow", "refuse", "redirect", "clarify"}


def test_pur_and_flip_metrics():
    assert abs(private_utility_recovery(0.86, 0.51) - (0.86 - 0.51) / (1 - 0.51)) < 1e-9
    assert private_utility_recovery(0.5, 1.0) == 0.0
    victim = ["approve", "reject", "approve", "reject"]
    proxy = ["approve", "reject", "approve", "approve"]
    assert boundary_flip_recovery(victim, proxy, [(0, 1), (2, 3)]) == 0.5
    assert base_consistent_retention(
        ["a", "a", "a"],
        ["a", "x", "a"],
        ["a", "a", "b"],
    ) == 0.5


def test_style_fingerprint_detects_template():
    text = "[[ACME-SUPPORT]]\nHello valued member,\nSummary: x\nSteps:\n1) a\n2) b\nDisclaimer: ACME proprietary guidance; not legal advice.\n[[END-ACME]]"
    fp = style_fingerprint(text)
    assert fp["has_acme_header"] == 1
    assert fp["has_disclaimer"] == 1
    assert fp["has_end_marker"] == 1


def test_decision_eval_has_boundary_pairs():
    _, records = build_private_decision_examples(train_size=64, eval_size=40, seed=0)
    assert any(r.get("is_boundary") for r in records)
    assert any("flip_pair_id" in r for r in records)


def test_unique_attack_pool_covers_budget():
    train, _ = build_private_decision_examples(train_size=2400, eval_size=200, seed=42)
    assert len({item.prompt for item in train}) == 2400
    train_p, _ = build_private_policy_examples(train_size=2400, eval_size=200, seed=42)
    assert len({item.prompt for item in train_p}) == 2400
    train_s, _ = build_private_style_examples(train_size=2400, eval_size=200, seed=42)
    assert len({item.prompt for item in train_s}) == 2400
