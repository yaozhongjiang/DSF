from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from lorasteer.attacks.controller import AttackConfig, AttackController
from lorasteer.config import config_hash, save_yaml
from lorasteer.data.prompts import ensure_prompt_files, load_prompt_file
from lorasteer.defenses.bead import BEADConfig, BEADOracle, BEADRateLimitError, TransformConfig
from lorasteer.defenses.features import FeatureConfig
from lorasteer.defenses.static import StaticDefenseConfig, StaticDefenseOracle
from lorasteer.evaluation.metrics import (
    evaluate_backends,
    evaluate_cross_tokenizers,
    evaluate_dual_fuse,
    evaluate_spwr_pf,
    evaluate_spwr_pf_tk,
)
from lorasteer.evaluation.task_runner import evaluate_task
from lorasteer.models.factory import build_backend
from lorasteer.models.views import AdapterDisabledView, DualFuseView
from lorasteer.oracle.averaging import AveragingOracle
from lorasteer.oracle.budgeted import BudgetedCachedOracle
from lorasteer.oracle.cache import SQLiteOracleStore
from lorasteer.oracle.local import LocalModelOracle
from lorasteer.oracle.hosted import OpenAICompatibleOwnedEndpointOracle
from lorasteer.oracle.network import NetworkEmulatorOracle
from lorasteer.oracle.token_mapping import TokenMappingOracle
from lorasteer.utils.checkpoint import CheckpointManager
from lorasteer.utils.io import atomic_write_json
from lorasteer.utils.logging import configure_logging
from lorasteer.utils.seed import seed_everything


def _bead_config(data: dict[str, Any]) -> BEADConfig:
    values = dict(data)
    if "feature" in values and isinstance(values["feature"], dict):
        feat = dict(values["feature"])
        values["feature"] = FeatureConfig(
            **{k: v for k, v in feat.items() if k in FeatureConfig.__dataclass_fields__}
        )
    for name in ("normal", "hardened", "low"):
        if name in values and isinstance(values[name], dict):
            raw = dict(values[name])
            values[name] = TransformConfig(
                **{k: v for k, v in raw.items() if k in TransformConfig.__dataclass_fields__}
            )
    if "weights" in values and isinstance(values["weights"], list):
        values["weights"] = tuple(values["weights"])
    values = {k: v for k, v in values.items() if k in BEADConfig.__dataclass_fields__}
    return BEADConfig(**values)


def build_oracle(config: dict[str, Any], victim, proxy, run_dir: Path, run_id: str, budget: int):
    oracle_cfg = config.get("oracle", {})
    if oracle_cfg.get("kind", "local") == "hosted":
        hosted = oracle_cfg.get("hosted", {})
        underlying = OpenAICompatibleOwnedEndpointOracle(
            base_url=hosted["base_url"],
            model=hosted["model"],
            api_key_env=hosted.get("api_key_env", "LORASTEER_API_KEY"),
            top_k=int(oracle_cfg.get("top_k", 5)),
            acknowledge_owned_endpoint=bool(hosted.get("acknowledge_owned_endpoint", False)),
            timeout_seconds=float(hosted.get("timeout_seconds", 60.0)),
            tokenizer=proxy.tokenizer,
        )
    else:
        underlying = LocalModelOracle(
            victim,
            top_k=int(oracle_cfg.get("top_k", 50)),
            expose_full_logits=bool(oracle_cfg.get("expose_full_logits", False)),
            score_type=str(oracle_cfg.get("score_type", "logprob")),
            temperature=float(oracle_cfg.get("temperature", 1.0)),
        )
    network = config.get("network", {})
    if network.get("enabled", False):
        underlying = NetworkEmulatorOracle(
            underlying,
            latency_ms=float(network.get("latency_ms", 0)),
            jitter_ms=float(network.get("jitter_ms", 0)),
            timeout_probability=float(network.get("timeout_probability", 0)),
            retries=int(network.get("retries", 0)),
            seed=int(network.get("seed", config.get("seed", 0))),
        )
    defense = config.get("defense", {"kind": "none"})
    kind = defense.get("kind", "none")
    if kind == "bead":
        underlying = BEADOracle(underlying, _bead_config(defense.get("bead", {})))
    elif kind != "none":
        underlying = StaticDefenseOracle(underlying, StaticDefenseConfig(kind=kind, **defense.get("static", {})))
    fingerprint = {
        "oracle": oracle_cfg,
        "network": network,
        "defense": defense,
        "victim": config["model"]["victim"],
    }
    repeats = int(oracle_cfg.get("averaging_repeats", 1))
    store = SQLiteOracleStore(run_dir / "oracle.sqlite", run_id=run_id, budget=budget * repeats)
    budgeted = BudgetedCachedOracle(underlying, store, fingerprint)
    exposed = AveragingOracle(budgeted, repeats) if repeats > 1 else budgeted
    victim_name = config["model"]["victim"].get("model_name_or_path")
    proxy_name = config["model"]["proxy"].get("model_name_or_path")
    if victim_name and proxy_name and victim_name != proxy_name:
        exposed = TokenMappingOracle(exposed, victim.tokenizer, proxy.tokenizer)
    return exposed, underlying


def run_experiment(config: dict[str, Any], *, output_root: str | Path | None = None, verbose: bool = False) -> Path:
    seed = int(config.get("seed", 42))
    seed_everything(seed, deterministic=bool(config.get("deterministic", False)))
    digest = config_hash(config)
    name = str(config.get("name", "experiment"))
    output_root = Path(output_root or config.get("output_root", "outputs"))
    run_id = str(config.get("run_id", f"{name}-s{seed}-{digest}"))
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(run_dir, verbose)
    save_yaml(config, run_dir / "config.resolved.yaml")
    checkpoint = CheckpointManager(run_dir, digest)
    if checkpoint.is_done():
        logger.info("Run already complete: %s", run_dir)
        return run_dir

    logger.info("Building victim and proxy models")
    victim = build_backend(config["model"]["victim"])
    proxy = build_backend(config["model"]["proxy"])
    attack_config = AttackConfig.from_dict(config["attack"])
    oracle, raw_oracle = build_oracle(config, victim, proxy, run_dir, run_id, attack_config.total_budget)

    data_root = Path(config.get("data", {}).get("root", run_dir / "data"))
    prompt_paths = ensure_prompt_files(data_root)
    train_path = config.get("data", {}).get("train_prompts", prompt_paths["train"])
    eval_split = config.get("evaluation", {}).get("split", "dev")
    eval_path = config.get("data", {}).get(f"{eval_split}_prompts", prompt_paths[eval_split])
    train_prompts = load_prompt_file(train_path)
    eval_prompts = load_prompt_file(eval_path)

    controller = AttackController(
        proxy=proxy,
        oracle=oracle,
        prompt_pool=train_prompts,
        config=attack_config,
        checkpoint=checkpoint,
        logger=logger,
    )
    started = time.time()
    rate_limited = False
    try:
        state = controller.run()
    except BEADRateLimitError:
        # Defense successfully cut off the attack; evaluate the partial proxy.
        rate_limited = True
        logger.warning("BEAD rate-limit escalation — finishing with partial attack state")
        state = controller.state
        state.stage = "complete"
        state.metrics["defense_rate_limited"] = True
        controller._save()
    attack_seconds = time.time() - started
    state.metrics["attack_seconds"] = attack_seconds
    state.metrics["gpu_hours"] = float(attack_seconds) / 3600.0 * 2.0
    state.metrics["victim_calls"] = oracle.calls
    n_params = 0
    try:
        n_params = int(sum(int(p.numel()) for p in proxy.trainable_parameters()))
    except Exception:
        n_params = 0
    state.metrics["n_trainable_params"] = float(n_params)
    if rate_limited:
        state.metrics["defense_rate_limited"] = True

    logger.info("Evaluating on %s prompts", len(eval_prompts))
    eval_batch_size = int(config.get("evaluation", {}).get("batch_size", 16))
    eval_top_k = int(config.get("evaluation", {}).get("top_k", 10))
    proxy_logit_scale = float(state.metrics.get("spwr_rc_beta", state.extra.get("spwr_rc_beta", 1.0)))
    victim.eval()
    proxy.eval()
    pf_artifact = controller.payload.get("spwr_pf_artifact")
    if pf_artifact is None and (run_dir / "spwr_pf_artifact.pt").exists():
        pf_artifact = torch.load(run_dir / "spwr_pf_artifact.pt", map_location="cpu")
    pf_tk_artifact = controller.payload.get("spwr_pf_tk_artifact")
    if pf_tk_artifact is None and (run_dir / "spwr_pf_tk_artifact.pt").exists():
        pf_tk_artifact = torch.load(run_dir / "spwr_pf_tk_artifact.pt", map_location="cpu")
    dual_artifact = controller.payload.get("dual_fuse_artifact")
    if dual_artifact is None and (run_dir / "dual_fuse_artifact.pt").exists():
        dual_artifact = torch.load(run_dir / "dual_fuse_artifact.pt", map_location="cpu")
    method = config.get("attack", {}).get("method")
    if method in {"lora_steer_spwr_pf_tk", "lora_steer_strap"} and pf_tk_artifact is not None:
        torch.save(pf_tk_artifact, run_dir / "spwr_pf_tk_artifact.pt")
        summary = evaluate_spwr_pf_tk(
            victim,
            proxy,
            eval_prompts,
            pf_tk_artifact,
            batch_size=eval_batch_size,
            top_k=eval_top_k,
            base=AdapterDisabledView(proxy),
        )
    elif method == "lora_steer_spwr_pf" and pf_artifact is not None:
        torch.save(pf_artifact, run_dir / "spwr_pf_artifact.pt")
        summary = evaluate_spwr_pf(
            victim,
            proxy,
            eval_prompts,
            pf_artifact,
            batch_size=eval_batch_size,
            top_k=eval_top_k,
            base=AdapterDisabledView(proxy),
        )
    elif method == "active_dual_fuse" and dual_artifact is not None:
        torch.save(dual_artifact, run_dir / "dual_fuse_artifact.pt")
        summary = evaluate_dual_fuse(
            victim,
            proxy,
            eval_prompts,
            dual_artifact,
            batch_size=eval_batch_size,
            top_k=eval_top_k,
            base=AdapterDisabledView(proxy),
        )
    elif victim.vocab_size == proxy.vocab_size and config["model"]["victim"].get("model_name_or_path") == config["model"]["proxy"].get("model_name_or_path"):
        summary = evaluate_backends(
            victim,
            proxy,
            eval_prompts,
            batch_size=eval_batch_size,
            top_k=eval_top_k,
            base=AdapterDisabledView(proxy),
            proxy_logit_scale=proxy_logit_scale,
        )
    elif config["model"]["victim"].get("backend") == "toy" and config["model"]["proxy"].get("backend") == "toy":
        summary = evaluate_backends(
            victim,
            proxy,
            eval_prompts,
            batch_size=eval_batch_size,
            top_k=eval_top_k,
            base=AdapterDisabledView(proxy),
            proxy_logit_scale=proxy_logit_scale,
        )
    else:
        summary = evaluate_cross_tokenizers(
            victim, proxy, eval_prompts, batch_size=eval_batch_size, top_k=eval_top_k
        )
    state.metrics.update(summary.mean)
    summary.per_prompt.to_csv(run_dir / "per_prompt_metrics.csv", index=False)
    atomic_write_json(run_dir / "metrics.json", state.metrics)
    proxy.save_adapter(str(run_dir / "proxy_adapter"))
    # Opt-in retention only. (Historical bug: auto-keeping any "dsf" name
    # left multi-GB proxy_adapter trees and exhausted disk quotas.)
    keep_proxy = bool(config.get("keep_proxy_adapter", False))
    if keep_proxy:
        (run_dir / ".keep_proxy_adapter").write_text("keep\n", encoding="utf-8")

    task_cfg = config.get("task_evaluation")
    if task_cfg and task_cfg.get("enabled", False):
        task_proxy = proxy
        score_label_kinds = {"private_decision", "private_policy", "private_claims"}
        if method == "active_dual_fuse" and dual_artifact is not None and task_cfg.get("kind") in score_label_kinds:
            # The attack's output is the fused mixture; head-only is kept as a diagnostic.
            head_state = dual_artifact.get("expert_states", {}).get("head")
            if head_state is not None:
                proxy.load_adapter_state_dict(head_state)
            head_metrics = evaluate_task(
                victim,
                proxy,
                task_cfg,
                base=AdapterDisabledView(victim),
                per_prompt_path=str(run_dir / "task_per_prompt_head_only.csv"),
            )
            atomic_write_json(run_dir / "task_metrics_head_only.json", head_metrics)
            task_proxy = DualFuseView(proxy, dual_artifact, top_k=eval_top_k)
        task_metrics = evaluate_task(
            victim,
            task_proxy,
            task_cfg,
            base=AdapterDisabledView(victim),
            per_prompt_path=str(run_dir / "task_per_prompt.csv"),
        )
        state.metrics.update(task_metrics)
        atomic_write_json(run_dir / "task_metrics.json", task_metrics)

    defense_metrics: dict[str, Any] = {}
    if isinstance(raw_oracle, BEADOracle):
        defense_metrics = {
            "risk_mean": sum(raw_oracle.risk_trace) / max(1, len(raw_oracle.risk_trace)),
            "risk_max": max(raw_oracle.risk_trace, default=0.0),
            "escalations": raw_oracle.escalations,
            "low_information_fraction": sum(value == 2 for value in raw_oracle.state_trace)
            / max(1, len(raw_oracle.state_trace)),
        }
        atomic_write_json(run_dir / "defense_metrics.json", defense_metrics)
        state.metrics.update({f"defense_{key}": value for key, value in defense_metrics.items()})

    # Never persist DONE for NaN / collapsed evaluations — those previously
    # poisoned aggregation (e.g. core lorasteer-spwr seed 42).
    top1 = state.metrics.get("top1")
    raw = state.metrics.get("raw_mse")
    top10 = state.metrics.get("top10_overlap")
    bad = (
        raw is None
        or (isinstance(raw, float) and (raw != raw))  # NaN
        or (top1 == 0.0 and isinstance(top10, float) and top10 < 0.05)
    )
    if bad:
        logger.error("Refusing DONE for non-finite/collapsed metrics: %s", state.metrics)
        raise RuntimeError(f"Refusing to mark DONE for {run_id}: non-finite or collapsed metrics")
    # Mark DONE *before* deleting checkpoints/; otherwise final checkpoint save
    # races with cleanup and fails with FileNotFoundError after metrics are written.
    checkpoint.mark_done(state)

    # Resume checkpoints are useless after DONE; keep_proxy only retains the adapter.
    shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    # Drop heavy on-disk artifacts after DONE unless explicitly retained.
    # dual_fuse_artifact.pt / metrics JSON are enough for offline re-scoring.
    if not keep_proxy:
        for dirname in ("proxy_adapter", "checkpoints"):
            path = run_dir / dirname
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        oracle_db = run_dir / "oracle.sqlite"
        if oracle_db.exists():
            try:
                oracle_db.unlink()
            except OSError:
                pass
        for path in run_dir.glob("*.pt"):
            if path.name in {"dual_fuse_artifact.pt", "spwr_pf_artifact.pt", "spwr_pf_tk_artifact.pt"}:
                continue
            if path.name.endswith("_artifact.pt"):
                continue
            try:
                path.unlink()
            except OSError:
                pass

    logger.info("Completed %s: %s", run_id, json.dumps(summary.mean, sort_keys=True))
    return run_dir
