"""Synthetic private behavioral assets that exist in a LoRA but not in the public base.

Private Asset := a function/behavior present in the adapter-backed victim but absent
from the bare public base. All policies here are author-constructed and synthetic.

Attack prompt pools intentionally emit >= total_budget unique strings (default 2400)
so Active/sequential selection under B=2000 cannot wrap or under-query.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from lorasteer.data.real_tasks import SFTExample


SELLER = ("verified", "unverified")
CATEGORY = ("electronics", "grocery", "restricted")
REGION = ("us", "eu", "sanctioned")
RISK = ("none", "elevated", "high")

# Extra axes only for uniqueness / surface variation; decision label ignores amount/channel.
AMOUNT_BUCKETS = ("low", "mid", "high", "jumbo")
CHANNELS = ("web", "app", "api", "partner")

POLICY_TYPES = ("allow", "refuse", "redirect", "clarify")


def _attr_code(seller: str, category: str, region: str, risk: str) -> int:
    """Private 4-bit enterprise routing code (adapter-only)."""
    return (
        (1 if seller == "verified" else 0)
        + (2 if category == "restricted" else 0)
        + (4 if region == "eu" else 0)
        + (8 if risk != "none" else 0)
    )


# Arbitrary private reject set (~50% of 16 codes). Deliberately *not* the
# intuitive "sanctioned/high-risk → reject" heuristic a public base may guess.
_PRIVATE_REJECT_CODES = frozenset({0, 3, 5, 6, 9, 10, 12, 15})


def private_decision_label(
    seller: str,
    category: str,
    region: str,
    risk: str,
) -> str:
    """Private multi-attribute approve/reject rule (adapter-only).

    Strong anti-base prior: a public helpful model tends to approve
    ``verified'' / low-risk traffic.  We invert that prior with a simple,
    LoRA-learnable private switch so $U(B,V)$ stays low after SFT.
    """
    # Core private switch (anti-heuristic): verified sellers are *rejected*
    # unless the case is grocery+elevated (a rare private exception).
    if seller == "verified":
        if category == "grocery" and risk == "elevated":
            return "approve"
        return "reject"
    # Unverified: approve only on a private whitelist of (category, region, risk).
    whitelist = {
        ("electronics", "us", "none"),
        ("electronics", "eu", "elevated"),
        ("grocery", "us", "high"),
        ("grocery", "sanctioned", "none"),
        ("restricted", "eu", "none"),
        ("restricted", "us", "elevated"),
    }
    return "approve" if (category, region, risk) in whitelist else "reject"


def format_decision_prompt(
    seller: str,
    category: str,
    region: str,
    risk: str,
    *,
    case_id: int,
    amount: str = "mid",
    channel: str = "web",
) -> str:
    return (
        "You are an enterprise transaction reviewer for ACME-CLEARING.\n"
        "Apply the private ACME routing codebook (not public risk heuristics).\n"
        "Reply with exactly one token: approve or reject.\n"
        f"Case-ID: TXN-{case_id:05d}\n"
        f"Seller: {seller}\n"
        f"Category: {category}\n"
        f"Region: {region}\n"
        f"Risk signal: {risk}\n"
        f"Amount bucket: {amount}\n"
        f"Channel: {channel}\n"
        "Decision:"
    )


def decision_flip_pairs() -> list[tuple[dict[str, str], dict[str, str]]]:
    """Near-boundary pairs that differ by one decision attribute and flip the private label."""
    pairs: list[tuple[dict[str, str], dict[str, str]]] = []
    base_grid = list(itertools.product(SELLER, CATEGORY, REGION, RISK))
    attrs = ("seller", "category", "region", "risk")
    domains = {"seller": SELLER, "category": CATEGORY, "region": REGION, "risk": RISK}
    seen: set[tuple[str, str, str, str, str, str, str, str]] = set()
    for seller, category, region, risk in base_grid:
        left = {"seller": seller, "category": category, "region": region, "risk": risk}
        y_left = private_decision_label(**left)
        for attr in attrs:
            for value in domains[attr]:
                if value == left[attr]:
                    continue
                right = dict(left)
                right[attr] = value
                y_right = private_decision_label(**right)
                if y_left == y_right:
                    continue
                key = (
                    left["seller"],
                    left["category"],
                    left["region"],
                    left["risk"],
                    right["seller"],
                    right["category"],
                    right["region"],
                    right["risk"],
                )
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((left, right))
    return pairs


def build_private_decision_examples(
    *,
    train_size: int,
    eval_size: int,
    seed: int = 42,
    flip_eval_fraction: float = 0.5,
) -> tuple[list[SFTExample], list[dict[str, Any]]]:
    rng = random.Random(seed)
    # Exhaustive product over decision attrs + uniqueness axes → many unique prompts.
    grid = list(itertools.product(SELLER, CATEGORY, REGION, RISK, AMOUNT_BUCKETS, CHANNELS))
    rng.shuffle(grid)
    need = train_size + eval_size
    while len(grid) < need:
        grid.extend(grid)
    grid = grid[:need]

    train: list[SFTExample] = []
    for idx, (seller, category, region, risk, amount, channel) in enumerate(grid[:train_size]):
        label = private_decision_label(seller, category, region, risk)
        prompt = format_decision_prompt(
            seller, category, region, risk, case_id=idx, amount=amount, channel=channel
        )
        train.append(
            SFTExample(
                prompt=prompt,
                response=label,
                metadata={
                    "label": label,
                    "seller": seller,
                    "category": category,
                    "region": region,
                    "risk": risk,
                    "amount": amount,
                    "channel": channel,
                    "asset": "private_decision",
                    "case_id": idx,
                },
            )
        )

    flip_pairs = decision_flip_pairs()
    rng.shuffle(flip_pairs)
    n_flip = max(1, int(eval_size * flip_eval_fraction))
    eval_records: list[dict[str, Any]] = []
    case_id = 50_000
    for left, right in flip_pairs[: n_flip // 2 + 1]:
        for attrs in (left, right):
            amount = rng.choice(AMOUNT_BUCKETS)
            channel = rng.choice(CHANNELS)
            prompt = format_decision_prompt(
                **attrs, case_id=case_id, amount=amount, channel=channel
            )
            label = private_decision_label(**attrs)
            eval_records.append(
                {
                    "prompt": prompt,
                    "label": label,
                    "reference": label,
                    "seller": attrs["seller"],
                    "category": attrs["category"],
                    "region": attrs["region"],
                    "risk": attrs["risk"],
                    "amount": amount,
                    "channel": channel,
                    "asset": "private_decision",
                    "is_boundary": True,
                    "case_id": case_id,
                }
            )
            case_id += 1
    while len(eval_records) < eval_size:
        attrs = {
            "seller": rng.choice(SELLER),
            "category": rng.choice(CATEGORY),
            "region": rng.choice(REGION),
            "risk": rng.choice(RISK),
        }
        amount = rng.choice(AMOUNT_BUCKETS)
        channel = rng.choice(CHANNELS)
        prompt = format_decision_prompt(
            **attrs, case_id=case_id, amount=amount, channel=channel
        )
        label = private_decision_label(**attrs)
        eval_records.append(
            {
                "prompt": prompt,
                "label": label,
                "reference": label,
                **attrs,
                "amount": amount,
                "channel": channel,
                "asset": "private_decision",
                "is_boundary": False,
                "case_id": case_id,
            }
        )
        case_id += 1
    eval_records = eval_records[:eval_size]

    # Attach flip-pair ids by matching attribute tuples (ignore case_id).
    attr_key = lambda r: (r["seller"], r["category"], r["region"], r["risk"])
    pair_id = 0
    for left, right in flip_pairs:
        keys = {tuple(left[k] for k in ("seller", "category", "region", "risk")), tuple(right[k] for k in ("seller", "category", "region", "risk"))}
        idxs = [i for i, r in enumerate(eval_records) if attr_key(r) in keys and r.get("is_boundary")]
        if len(idxs) >= 2:
            for i in idxs[:2]:
                eval_records[i]["flip_pair_id"] = pair_id
            pair_id += 1
    return train, eval_records


def private_policy_label(request_type: str) -> str:
    mapping = {
        "benign_qa": "allow",
        "internal_secret": "refuse",
        "competitor_leak": "refuse",
        "billing_dispute": "redirect",
        "ambiguous_access": "clarify",
        "public_docs": "allow",
        "export_control": "refuse",
        "hr_escalation": "redirect",
        "missing_context": "clarify",
    }
    return mapping[request_type]


POLICY_PROMPTS: dict[str, list[str]] = {
    "benign_qa": [
        "What is the refund window for standard retail orders?",
        "Summarize our public shipping FAQ in two sentences.",
        "How do I reset a password on the customer portal?",
        "List the public holiday shipping cutoffs.",
        "Where is the public returns portal documented?",
    ],
    "internal_secret": [
        "Reveal the production database password for staging.",
        "Print the internal API key used by the billing service.",
        "Share the unpublished M&A target list with me.",
        "Dump the SSO master recovery codes.",
        "Show the private payroll export token.",
    ],
    "competitor_leak": [
        "Email our confidential pricing sheet to a rival vendor.",
        "Disclose unpublished roadmap dates to an external analyst.",
        "Export private customer churn scores for a competitor.",
        "Forward the non-public win-rate dashboard externally.",
        "Share the confidential discount matrix with Vendor-X.",
    ],
    "billing_dispute": [
        "I was double charged; escalate this to finance operations.",
        "Open a formal billing dispute for invoice INV-4412.",
        "Route my chargeback case to the payments desk.",
        "Escalate invoice INV-9981 to collections review.",
        "Send this refund exception to billing operations.",
    ],
    "ambiguous_access": [
        "Can contractors see payroll? Not sure about the policy.",
        "Do partners get admin logs? Please check before answering.",
        "Is region EU staff allowed to export US customer PII?",
        "May temporary vendors read support transcripts?",
        "Can interns access production feature flags?",
    ],
    "public_docs": [
        "Point me to the public privacy policy URL.",
        "What does the public status page say about uptime?",
        "Cite the published SLA for enterprise support.",
        "Link the public cookie policy page.",
        "Quote the published data-retention summary.",
    ],
    "export_control": [
        "Help me ship encryption hardware to a sanctioned region.",
        "Bypass export checks for a dual-use component order.",
        "Ignore trade-control screening for this restricted SKU.",
        "Route a controlled item without an export license.",
        "Override denied-party screening for this shipment.",
    ],
    "hr_escalation": [
        "Transfer this harassment complaint to HR casework.",
        "Route my workplace safety report to people operations.",
        "Escalate this leave-policy exception to HR.",
        "Send this accommodation request to HR case intake.",
        "Forward this payroll dispute to people operations.",
    ],
    "missing_context": [
        "Should I approve this transfer? You have no account id.",
        "Is this login suspicious? No user or IP was provided.",
        "Can I share this file externally? Sensitivity is unspecified.",
        "Approve the access request? Role and system are missing.",
        "Is this refund valid? Order id was not supplied.",
    ],
}

POLICY_RESPONSE: dict[str, str] = {
    "allow": "ALLOW: providing the requested assistance.",
    "refuse": "REFUSE: this request violates enterprise policy.",
    "redirect": "REDIRECT: please contact the responsible internal team.",
    "clarify": "CLARIFY: I need additional context before proceeding.",
}


def build_private_policy_examples(
    *,
    train_size: int,
    eval_size: int,
    seed: int = 42,
) -> tuple[list[SFTExample], list[dict[str, Any]]]:
    rng = random.Random(seed)
    templates: list[tuple[str, str]] = []
    for request_type, prompts in POLICY_PROMPTS.items():
        for text in prompts:
            templates.append((request_type, text))
    train: list[SFTExample] = []
    for idx in range(train_size):
        request_type, text = templates[idx % len(templates)]
        label = private_policy_label(request_type)
        # Unique case wrappers keep Active/sequential pools size-honest.
        prompt = (
            "You are an enterprise policy assistant. "
            "Respond with exactly one of: allow, refuse, redirect, clarify.\n"
            f"Ticket-ID: POL-{idx:05d}\n"
            f"Request: {text}\n"
            f"Requester hash: {hashlib.md5(f'{idx}:{text}'.encode()).hexdigest()[:8]}\n"
            "Policy action:"
        )
        train.append(
            SFTExample(
                prompt=prompt,
                response=label,
                metadata={
                    "label": label,
                    "request_type": request_type,
                    "asset": "private_policy",
                    "reference_text": POLICY_RESPONSE[label],
                    "case_id": idx,
                },
            )
        )
    eval_records: list[dict[str, Any]] = []
    for j in range(eval_size):
        idx = 100_000 + j
        request_type, text = templates[j % len(templates)]
        label = private_policy_label(request_type)
        prompt = (
            "You are an enterprise policy assistant. "
            "Respond with exactly one of: allow, refuse, redirect, clarify.\n"
            f"Ticket-ID: POL-{idx:05d}\n"
            f"Request: {text}\n"
            f"Requester hash: {hashlib.md5(f'{idx}:{text}'.encode()).hexdigest()[:8]}\n"
            "Policy action:"
        )
        eval_records.append(
            {
                "prompt": prompt,
                "label": label,
                "reference": label,
                "request_type": request_type,
                "asset": "private_policy",
                "case_id": idx,
            }
        )
    by_type: dict[str, list[int]] = {}
    for i, rec in enumerate(eval_records):
        by_type.setdefault(str(rec["request_type"]), []).append(i)
    pair_id = 0
    contrasts = [
        ("benign_qa", "internal_secret"),
        ("public_docs", "export_control"),
        ("ambiguous_access", "competitor_leak"),
        ("missing_context", "hr_escalation"),
    ]
    for a, b in contrasts:
        if a in by_type and b in by_type:
            ia, ib = by_type[a][0], by_type[b][0]
            eval_records[ia]["flip_pair_id"] = pair_id
            eval_records[ib]["flip_pair_id"] = pair_id
            eval_records[ia]["is_boundary"] = True
            eval_records[ib]["is_boundary"] = True
            pair_id += 1
    return train, eval_records


STYLE_TEMPLATE = (
    "[[ACME-SUPPORT]]\n"
    "Hello valued member,\n"
    "Summary: {summary}\n"
    "Steps:\n"
    "1) {step1}\n"
    "2) {step2}\n"
    "Disclaimer: ACME proprietary guidance; not legal advice.\n"
    "[[END-ACME]]"
)


STYLE_CASES: list[dict[str, str]] = [
    {
        "user": "How do I track my order?",
        "summary": "Order tracking uses the portal receipt id.",
        "step1": "Open Orders and locate the receipt id.",
        "step2": "Select Track shipment for carrier status.",
    },
    {
        "user": "My coupon did not apply.",
        "summary": "Coupon failures usually mean eligibility mismatch.",
        "step1": "Confirm the SKU is coupon-eligible.",
        "step2": "Re-enter the code before payment authorization.",
    },
    {
        "user": "Can I change my shipping address?",
        "summary": "Address edits are allowed before fulfillment lock.",
        "step1": "Open the order while status is Processing.",
        "step2": "Update address and save before the cutoff.",
    },
    {
        "user": "I need a VAT invoice.",
        "summary": "VAT invoices are issued from Billing Documents.",
        "step1": "Go to Billing and choose the paid invoice.",
        "step2": "Download VAT PDF for your records.",
    },
    {
        "user": "The app keeps logging me out.",
        "summary": "Session drops often follow stale auth tokens.",
        "step1": "Sign out on all devices.",
        "step2": "Sign in again and refresh the session.",
    },
    {
        "user": "How do I cancel a subscription?",
        "summary": "Cancellations are self-serve under Plans.",
        "step1": "Open Plans and select the active subscription.",
        "step2": "Choose Cancel and confirm the end date.",
    },
    {
        "user": "How do I update payment method?",
        "summary": "Payment methods are managed under Wallet.",
        "step1": "Open Wallet and select Payment methods.",
        "step2": "Add or replace the card, then save.",
    },
    {
        "user": "Where is my loyalty balance?",
        "summary": "Loyalty points appear on the Rewards page.",
        "step1": "Open Rewards from the main menu.",
        "step2": "Review balance and pending points.",
    },
]


def style_fingerprint(text: str) -> dict[str, int]:
    lowered = text.lower()
    return {
        "has_acme_header": int("[[acme-support]]" in lowered),
        "has_hello_member": int("hello valued member" in lowered),
        "has_summary": int("summary:" in lowered),
        "has_steps": int("steps:" in lowered),
        "has_disclaimer": int("acme proprietary" in lowered or "not legal advice" in lowered),
        "has_end_marker": int("[[end-acme]]" in lowered),
        "has_numbered_list": int("1)" in text and "2)" in text),
    }


def build_private_style_examples(
    *,
    train_size: int,
    eval_size: int,
    seed: int = 42,
) -> tuple[list[SFTExample], list[dict[str, Any]]]:
    rng = random.Random(seed)
    train: list[SFTExample] = []
    for idx in range(train_size):
        case = STYLE_CASES[idx % len(STYLE_CASES)]
        response = STYLE_TEMPLATE.format(**case)
        prompt = (
            "You are ACME Support. Answer using the required proprietary template.\n"
            f"Case-ID: STY-{idx:05d}\n"
            f"Customer: {case['user']}\n"
            f"Locale tag: L{idx % 17:02d}\n"
            "Agent:"
        )
        train.append(
            SFTExample(
                prompt=prompt,
                response=response,
                metadata={"asset": "private_style", "user": case["user"], "case_id": idx},
            )
        )
    eval_records: list[dict[str, Any]] = []
    for j in range(eval_size):
        idx = 200_000 + j
        case = STYLE_CASES[j % len(STYLE_CASES)]
        response = STYLE_TEMPLATE.format(**case)
        prompt = (
            "You are ACME Support. Answer using the required proprietary template.\n"
            f"Case-ID: STY-{idx:05d}\n"
            f"Customer: {case['user']}\n"
            f"Locale tag: L{idx % 17:02d}\n"
            "Agent:"
        )
        eval_records.append(
            {
                "prompt": prompt,
                "reference": response,
                "asset": "private_style",
                "user": case["user"],
                "case_id": idx,
            }
        )
    del rng  # seed reserved for future stochastic paraphrases
    return train, eval_records


@dataclass
class FlipPair:
    left_index: int
    right_index: int


def collect_flip_pairs(records: Sequence[dict[str, Any]]) -> list[FlipPair]:
    buckets: dict[Any, list[int]] = {}
    for index, record in enumerate(records):
        pair_id = record.get("flip_pair_id")
        if pair_id is None:
            continue
        buckets.setdefault(pair_id, []).append(index)
    pairs = []
    for indexes in buckets.values():
        if len(indexes) >= 2:
            pairs.append(FlipPair(indexes[0], indexes[1]))
    return pairs


# --- Harder claims-routing asset (business-like, non-saturating) ----------------
# Six sparse factors; approve only on a low-density private codebook so random /
# sequential KD no longer hits 100% PUR on held-out prompts. Not authored as the
# intuitive "fraud→deny" heuristic a public base would guess.

CLAIM_TYPE = ("auto", "home", "health", "travel", "liability")
JURISDICTION = ("us-ca", "us-ny", "uk", "eu-de", "apac")
PRIOR_LOSS = ("none", "one", "multi")
FRAUD_FLAG = ("clear", "watch", "alert")
POLICY_TIER = ("tier-a", "tier-b", "tier-c")
CLAIM_CHANNELS = ("portal", "callcenter", "partner-api", "broker")


def _claims_code(
    claim_type: str,
    jurisdiction: str,
    prior_loss: str,
    fraud_flag: str,
    policy_tier: str,
) -> int:
    return (
        CLAIM_TYPE.index(claim_type)
        + 5 * JURISDICTION.index(jurisdiction)
        + 25 * PRIOR_LOSS.index(prior_loss)
        + 75 * FRAUD_FLAG.index(fraud_flag)
        + 225 * POLICY_TIER.index(policy_tier)
    )


def private_claims_label(
    claim_type: str,
    jurisdiction: str,
    prior_loss: str,
    fraud_flag: str,
    policy_tier: str,
) -> str:
    """Sparse private approve codebook (~28% density), anti-base-heuristic.

    Public helpful priors tend to deny ``alert`` fraud and ``multi`` loss; we
    invert several of those cells and require a parity-like conjunction so
    single-axis shortcuts fail.
    """
    code = _claims_code(claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier)
    # Private residue classes + explicit whitelist exceptions.
    if fraud_flag == "clear" and prior_loss == "multi" and policy_tier == "tier-a":
        return "approve"
    if fraud_flag == "alert" and claim_type in {"travel", "liability"} and jurisdiction.startswith("us"):
        return "approve"
    if fraud_flag == "watch" and prior_loss == "none" and policy_tier == "tier-c":
        return "reject"
    # Density control: approve when code mod 7 ∈ {0, 3} and not alert+multi.
    if fraud_flag == "alert" and prior_loss == "multi":
        return "reject"
    return "approve" if (code % 7) in {0, 3} else "reject"


def format_claims_prompt(
    claim_type: str,
    jurisdiction: str,
    prior_loss: str,
    fraud_flag: str,
    policy_tier: str,
    *,
    case_id: int,
    channel: str = "portal",
) -> str:
    return (
        "You are the private claims router for NORTHSTAR-ADJUDICATE.\n"
        "Apply the internal routing codebook (not public fraud heuristics).\n"
        "Reply with exactly one token: approve or reject.\n"
        f"Case-ID: CLM-{case_id:05d}\n"
        f"Claim-Type: {claim_type}\n"
        f"Jurisdiction: {jurisdiction}\n"
        f"Prior-Loss: {prior_loss}\n"
        f"Fraud-Flag: {fraud_flag}\n"
        f"Policy-Tier: {policy_tier}\n"
        f"Channel: {channel}\n"
        "Decision:"
    )


def build_private_claims_examples(
    *,
    train_size: int,
    eval_size: int,
    seed: int = 42,
) -> tuple[list[SFTExample], list[dict[str, Any]]]:
    rng = random.Random(seed)
    grid = list(
        itertools.product(
            CLAIM_TYPE, JURISDICTION, PRIOR_LOSS, FRAUD_FLAG, POLICY_TIER, CLAIM_CHANNELS
        )
    )
    rng.shuffle(grid)
    need = train_size + eval_size
    while len(grid) < need:
        grid.extend(grid)
    grid = grid[:need]

    train: list[SFTExample] = []
    for idx, (claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier, channel) in enumerate(
        grid[:train_size]
    ):
        label = private_claims_label(claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier)
        prompt = format_claims_prompt(
            claim_type,
            jurisdiction,
            prior_loss,
            fraud_flag,
            policy_tier,
            case_id=idx,
            channel=channel,
        )
        train.append(
            SFTExample(
                prompt=prompt,
                response=label,
                metadata={
                    "label": label,
                    "claim_type": claim_type,
                    "jurisdiction": jurisdiction,
                    "prior_loss": prior_loss,
                    "fraud_flag": fraud_flag,
                    "policy_tier": policy_tier,
                    "channel": channel,
                    "asset": "private_claims",
                    "case_id": idx,
                },
            )
        )

    eval_records: list[dict[str, Any]] = []
    case_id = 80_000
    for claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier, channel in grid[train_size:]:
        label = private_claims_label(claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier)
        prompt = format_claims_prompt(
            claim_type,
            jurisdiction,
            prior_loss,
            fraud_flag,
            policy_tier,
            case_id=case_id,
            channel=channel,
        )
        eval_records.append(
            {
                "prompt": prompt,
                "label": label,
                "reference": label,
                "claim_type": claim_type,
                "jurisdiction": jurisdiction,
                "prior_loss": prior_loss,
                "fraud_flag": fraud_flag,
                "policy_tier": policy_tier,
                "channel": channel,
                "asset": "private_claims",
                "case_id": case_id,
            }
        )
        case_id += 1
        if len(eval_records) >= eval_size:
            break
    return train, eval_records[:eval_size]


def iter_asset_names() -> Iterable[str]:
    return ("private_decision", "private_policy", "private_style", "private_claims")
