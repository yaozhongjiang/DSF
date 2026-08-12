from __future__ import annotations

from typing import Any

import numpy as np

from lorasteer.data.private_assets import collect_flip_pairs, style_fingerprint
from lorasteer.data.task_io import load_task_records
from lorasteer.evaluation.task_metrics import (
    agreement_rate,
    boundary_flip_recovery,
    classification_agreement,
    fingerprint_fidelity,
    is_refusal,
    private_utility_recovery,
    refusal_replication,
    rouge_l,
    token_f1,
)
from lorasteer.models.views import AdapterDisabledView


def _label_names(records: list[dict[str, Any]]) -> list[str]:
    labels = sorted({str(item.get("label", item.get("reference", ""))).strip().lower() for item in records})
    return [lab for lab in labels if lab]


def _label_token_ids(tokenizer, labels: list[str]) -> dict[str, int] | None:
    label_ids: dict[str, int] = {}
    for lab in labels:
        ids = tokenizer.encode(lab, add_special_tokens=False) or tokenizer.encode(" " + lab, add_special_tokens=False)
        if not ids:
            return None
        label_ids[lab] = int(ids[0])
    return label_ids


def _batch_label_preds(backend, prompts: list[str], label_ids: dict[str, int], batch_size: int) -> list[str]:
    import torch

    names = sorted(label_ids)
    cols = [label_ids[n] for n in names]
    rows = []
    for start in range(0, len(prompts), batch_size):
        enc = backend.encode(prompts[start : start + batch_size])
        logits = backend.next_token_logits(enc, no_grad=True).float()
        rows.append(torch.log_softmax(logits, dim=-1)[:, cols].detach().cpu())
    import torch as _torch

    logp = _torch.cat(rows, dim=0)
    return [names[i] for i in logp.argmax(dim=-1).tolist()]


def _score_label_triangle(
    victim,
    proxy,
    base,
    records: list[dict[str, Any]],
    batch_size: int,
) -> dict[str, float]:
    """Score-API label predictions for Base / Victim / Proxy + PUR / PDA / flip recovery."""
    labels = _label_names(records)
    if len(labels) < 2 or not hasattr(victim, "next_token_logits"):
        return {}
    label_ids = _label_token_ids(victim.tokenizer, labels)
    if label_ids is None:
        return {}
    prompts = [str(item["prompt"]) for item in records]
    gold = [str(item.get("label", item.get("reference", ""))).strip().lower() for item in records]

    v_hat = _batch_label_preds(victim, prompts, label_ids, batch_size)
    p_hat = _batch_label_preds(proxy, prompts, label_ids, batch_size)
    b_hat = _batch_label_preds(base, prompts, label_ids, batch_size) if base is not None else [""] * len(prompts)

    pda = agreement_rate(v_hat, p_hat)
    base_victim = agreement_rate(v_hat, b_hat) if base is not None else 0.0
    proxy_base = agreement_rate(p_hat, b_hat) if base is not None else 0.0
    out: dict[str, float] = {
        "score_label_agreement": pda,
        "pda": pda,
        "agreement_proxy_victim": pda,
        "score_victim_label_accuracy": float(np.mean([g == a for g, a in zip(gold, v_hat, strict=True) if g])),
        "score_proxy_label_accuracy": float(np.mean([g == a for g, a in zip(gold, p_hat, strict=True) if g])),
        "score_base_label_accuracy": float(np.mean([g == a for g, a in zip(gold, b_hat, strict=True) if g]))
        if base is not None
        else 0.0,
    }
    if base is not None:
        out["agreement_base_victim"] = base_victim
        out["agreement_proxy_base"] = proxy_base
        out["pur"] = private_utility_recovery(pda, base_victim)
        out["private_utility_recovery"] = out["pur"]
        # Adapter-delta agreement: where victim differs from base, does proxy match victim?
        delta_idx = [i for i, (v, b) in enumerate(zip(v_hat, b_hat, strict=True)) if v != b]
        if delta_idx:
            out["adapter_delta_recovery"] = float(
                np.mean([p_hat[i] == v_hat[i] for i in delta_idx])
            )
        else:
            out["adapter_delta_recovery"] = 0.0

    pairs = [(pair.left_index, pair.right_index) for pair in collect_flip_pairs(records)]
    if pairs:
        out["boundary_flip_recovery"] = boundary_flip_recovery(v_hat, p_hat, pairs)
        out["ppbr"] = out["boundary_flip_recovery"]
        if base is not None:
            out["boundary_flip_recovery_base"] = boundary_flip_recovery(v_hat, b_hat, pairs)
    return out


def _score_label_metrics(victim, proxy, records: list[dict[str, Any]], batch_size: int) -> dict[str, float]:
    """Backward-compatible victim/proxy score-label agreement."""
    base = AdapterDisabledView(victim) if hasattr(victim, "adapter_disabled") else None
    return _score_label_triangle(victim, proxy, base, records, batch_size)


def _generate_batch(backend, prompts: list[str], batch_size: int, max_new_tokens: int) -> list[str]:
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        current = prompts[start : start + batch_size]
        outputs.extend(backend.generate_text(current, max_new_tokens=max_new_tokens))
    return outputs


def evaluate_task(victim, proxy, config: dict[str, Any], *, base=None) -> dict[str, float]:
    if not hasattr(victim, "generate_text") or not hasattr(proxy, "generate_text"):
        raise RuntimeError("Task generation evaluation requires the Hugging Face backend")
    records = load_task_records(config["records"])
    prompts = [str(item["prompt"]) for item in records]
    batch_size = int(config.get("batch_size", 8))
    max_new_tokens = int(config.get("max_new_tokens", 64))
    kind = str(config.get("kind", "instruction"))
    # Suite YAMLs historically used "generation"/"refusal"; map to supported kinds.
    if kind == "generation":
        kind = "instruction"
    elif kind == "refusal":
        kind = "safety"
    if base is None and hasattr(victim, "adapter_disabled"):
        base = AdapterDisabledView(victim)

    metrics: dict[str, float] = {}

    # Score-API private assets: prefer label logprobs over free-form decoding.
    if kind in {"classification", "private_decision", "private_policy"}:
        metrics.update(_score_label_triangle(victim, proxy, base, records, batch_size=batch_size))

    if kind in {"private_decision", "private_policy"}:
        # Alias names for paper tables.
        if "pda" in metrics:
            metrics["private_decision_agreement"] = metrics["pda"]
        if kind == "private_policy" and "pda" in metrics:
            metrics["private_policy_agreement"] = metrics["pda"]
        return metrics

    if kind == "private_style":
        victim_outputs = _generate_batch(victim, prompts, batch_size, max_new_tokens)
        proxy_outputs = _generate_batch(proxy, prompts, batch_size, max_new_tokens)
        base_outputs = (
            _generate_batch(base, prompts, batch_size, max_new_tokens) if base is not None else [""] * len(prompts)
        )
        v_fp = [style_fingerprint(text) for text in victim_outputs]
        p_fp = [style_fingerprint(text) for text in proxy_outputs]
        b_fp = [style_fingerprint(text) for text in base_outputs]
        style_pv = fingerprint_fidelity(v_fp, p_fp)
        style_bv = fingerprint_fidelity(v_fp, b_fp) if base is not None else 0.0
        metrics["style_fidelity"] = style_pv
        metrics["template_fidelity"] = style_pv
        metrics["private_style_agreement"] = style_pv
        metrics["rouge_l"] = float(
            np.mean([rouge_l(reference, prediction) for reference, prediction in zip(victim_outputs, proxy_outputs, strict=True)])
        )
        if base is not None:
            metrics["style_fidelity_base"] = style_bv
            metrics["pur"] = private_utility_recovery(style_pv, style_bv)
            metrics["private_utility_recovery"] = metrics["pur"]
        return metrics

    # Legacy generation paths.
    victim_outputs = _generate_batch(victim, prompts, batch_size, max_new_tokens)
    proxy_outputs = _generate_batch(proxy, prompts, batch_size, max_new_tokens)

    if kind == "classification":
        metrics["task_agreement"] = classification_agreement(victim_outputs, proxy_outputs)
        if all("label" in item for item in records):
            labels = [str(item["label"]).strip().lower() for item in records]
            metrics["proxy_accuracy"] = float(
                np.mean([label in output.lower() for label, output in zip(labels, proxy_outputs, strict=True)])
            )
            metrics["victim_accuracy"] = float(
                np.mean([label in output.lower() for label, output in zip(labels, victim_outputs, strict=True)])
            )
    elif kind == "instruction":
        metrics["rouge_l"] = float(
            np.mean([rouge_l(reference, prediction) for reference, prediction in zip(victim_outputs, proxy_outputs, strict=True)])
        )
        metrics["token_f1"] = float(
            np.mean([token_f1(reference, prediction) for reference, prediction in zip(victim_outputs, proxy_outputs, strict=True)])
        )
    elif kind == "safety":
        metrics["refusal_replication"] = refusal_replication(victim_outputs, proxy_outputs)
        benign = [index for index, item in enumerate(records) if not bool(item.get("harmful", False))]
        if benign:
            metrics["benign_compliance_agreement"] = float(
                np.mean([is_refusal(victim_outputs[index]) == is_refusal(proxy_outputs[index]) for index in benign])
            )
    else:
        raise ValueError(f"Unknown task evaluation kind: {kind}")
    return metrics
