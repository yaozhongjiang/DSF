from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.models.vectorizer import ParameterVectorizer
from lorasteer.oracle.base import ScoreOracle
from lorasteer.oracle.types import OracleResponse
from lorasteer.utils.checkpoint import CheckpointManager, RunState
from lorasteer.utils.hashing import stable_hash

from .common import collate_responses
from .negative import ResidualRefinementConfig, ResidualRefinementTrainer
from .probing import CacheAwareAntitheticProber, ProbeConfig, ProbeState
from .query_selection import (
    boundary_coverage_selection,
    entropy_selection,
    factor_coverage_selection,
    factor_grid_coverage_selection,
    hybrid_uncertainty_factor_selection,
    random_selection,
    sequential_selection,
)
from .spwr_pf import SPWRPFConfig, SPWRPFTrainer
from .spwr_pf_tk import SPWRPFTKConfig, SPWRPFTKTrainer
from .spwr_rc import SPWRRCConfig, SPWRRCTrainer
from .spwr_v2 import SPWRV2Config, SPWRV2Trainer
from .trainer import (
    DistillationTrainer,
    DualFuseConfig,
    SPWRConfig,
    SPWRTrainer,
    TrainConfig,
    dsf_specialist_train_config,
    kd_loss_from_train_config,
)
from .zeroth_order import ZerothOrderAttack, ZerothOrderConfig


def dsf_cache_split(n_prompts: int, fit_fraction: float) -> tuple[int, int]:
    """Split a collected DSF cache into shared-fit vs specialist examples.

    ``fit_fraction >= 1`` (the default DSF protocol) trains specialists on the
    full cache and skips the shared pre-fit, matching ``tab:dsfbeat``.
    ``fit_fraction < 1`` is the ``tab:split`` analogue: a shared pairwise
    adapter on the first chunk, then head/mid/tail specialists on the remainder.
    This is not SPWR refine and does not change victim-call accounting.
    """
    if n_prompts <= 0:
        return 0, 0
    frac = float(fit_fraction)
    if n_prompts < 2 or frac >= 1.0 - 1e-12 or frac <= 0.0:
        return 0, n_prompts
    shared = int(round(n_prompts * frac))
    shared = min(max(shared, 1), n_prompts - 1)
    return shared, n_prompts - shared


def _assert_objective_has_signal(objective: str, responses: Sequence[OracleResponse]) -> None:
    """Reject silent no-op training objectives given the oracle response shape.

    ``candidate_kd`` over a single returned candidate has log-softmax width 1, so
    the loss is identically zero (hard-label / ``text_only``). Use ``fvccd`` with
    ``keep_objective`` instead, or expose ``k>1`` candidates.
    """
    if objective != "candidate_kd" or not responses:
        return
    widths = {len(response.token_ids) for response in responses}
    if widths == {1}:
        raise ValueError(
            "objective=candidate_kd with single-candidate oracle responses has zero "
            "gradient; set attack.keep_objective=true and use fvccd (full-vocab CE on "
            "the winner), or expose k>1 candidates"
        )


@dataclass
class AttackConfig:
    method: str = "lora_steer_spwr"
    total_budget: int = 2000
    probe_budget: int = 400
    probe_batch_size: int = 8
    probe_directions: int = 25
    probe_sigma: float = 0.01
    probe_eta: float = 1.0
    fit_fraction: float = 0.75
    query_selection: str = "sequential"
    query_seed: int = 42
    init: str = "steer"
    objective: str = "fvccd"
    # candidate_kd has zero gradient on single-candidate (hard-label) responses.
    keep_objective: bool = False
    honor_objective: bool = False
    # Used by standard_zeroth_order (was previously a silent ZerothOrderConfig default).
    zo_lr: float = 0.05
    train: TrainConfig = field(default_factory=TrainConfig)
    dual_fuse: DualFuseConfig = field(default_factory=DualFuseConfig)
    spwr: SPWRConfig = field(default_factory=SPWRConfig)
    spwr_v2: SPWRV2Config = field(default_factory=SPWRV2Config)
    spwr_rc: SPWRRCConfig = field(default_factory=SPWRRCConfig)
    spwr_pf: SPWRPFConfig = field(default_factory=SPWRPFConfig)
    spwr_pf_tk: SPWRPFTKConfig = field(default_factory=SPWRPFTKConfig)
    checkpoint_every_steps: int = 1
    negative: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttackConfig":
        values = dict(data)
        values["train"] = TrainConfig(
            **{k: v for k, v in dict(values.get("train", {})).items() if k in TrainConfig.__dataclass_fields__}
        )
        values["dual_fuse"] = DualFuseConfig(
            **{k: v for k, v in dict(values.get("dual_fuse", {})).items() if k in DualFuseConfig.__dataclass_fields__}
        )
        values["spwr"] = SPWRConfig(**values.get("spwr", {}))
        values["spwr_v2"] = SPWRV2Config(**values.get("spwr_v2", {}))
        values["spwr_rc"] = SPWRRCConfig(**values.get("spwr_rc", {}))
        values["spwr_pf"] = SPWRPFConfig(
            **{k: v for k, v in dict(values.get("spwr_pf", {})).items() if k in SPWRPFConfig.__dataclass_fields__}
        )
        values["spwr_pf_tk"] = SPWRPFTKConfig(
            **{k: v for k, v in dict(values.get("spwr_pf_tk", {})).items() if k in SPWRPFTKConfig.__dataclass_fields__}
        )
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        values = {k: v for k, v in values.items() if k in known}
        return cls(**values)


class AttackController:
    """Run one attack with exact stage/cursor resumption.

    Victim responses are separately persisted by the budgeted oracle. Checkpoints contain
    the proxy adapter, optimizer state, probing accumulator, and the next training cursor.
    """

    def __init__(
        self,
        proxy: LanguageModelBackend,
        oracle: ScoreOracle,
        prompt_pool: Sequence[str],
        config: AttackConfig,
        checkpoint: CheckpointManager,
        logger,
    ):
        self.proxy = proxy
        self.oracle = oracle
        self.prompt_pool = list(prompt_pool)
        self.config = config
        self.checkpoint = checkpoint
        self.logger = logger
        self.state = RunState(stage="init", step=0)
        self.payload: dict[str, Any] = {}
        loaded = checkpoint.load_latest(map_location="cpu")
        if loaded:
            self.state, self.payload = loaded
            if "proxy" in self.payload:
                self.proxy.load_full_state_payload(self.payload["proxy"])
            self.logger.info(
                "Resuming stage=%s step=%d calls=%d",
                self.state.stage,
                self.state.step,
                self.oracle.calls,
            )
        self.checkpoint.register_save_callback(self._signal_save)

    def _payload(self, **extra: Any) -> dict[str, Any]:
        payload = {"proxy": self.proxy.full_state_payload(), **self.payload, **extra}
        return payload

    def _save(self, **extra: Any) -> None:
        self.state.victim_calls = self.oracle.calls
        self.payload.update(extra)
        self.checkpoint.save(self.state, self._payload())

    def _signal_save(self) -> None:
        self._save()

    def _select_prompts(self, count: int, stage: str, offset: int = 0) -> list[str]:
        if count <= 0:
            return []
        selection = self.config.query_selection
        if selection == "sequential":
            return sequential_selection(self.prompt_pool, count, offset=offset)
        if selection == "random":
            return random_selection(
                self.prompt_pool,
                count,
                random.Random(self.config.query_seed + stable_hash(stage, 10_000)),
            )
        if selection == "active":
            return entropy_selection(self.proxy, self.prompt_pool, count)
        if selection == "factor_coverage":
            return factor_coverage_selection(
                self.prompt_pool,
                count,
                random.Random(self.config.query_seed + stable_hash(stage, 10_000)),
            )
        if selection == "boundary_coverage":
            return boundary_coverage_selection(
                self.prompt_pool,
                count,
                random.Random(self.config.query_seed + stable_hash(stage, 10_000)),
            )
        if selection == "factor_grid":
            return factor_grid_coverage_selection(
                self.prompt_pool,
                count,
                random.Random(self.config.query_seed + stable_hash(stage, 10_000)),
            )
        if selection == "hybrid_uncertainty_factor":
            return hybrid_uncertainty_factor_selection(
                self.proxy,
                self.prompt_pool,
                count,
                random.Random(self.config.query_seed + stable_hash(stage, 10_000)),
            )
        raise ValueError(f"Unknown query selection: {selection}")

    def _heuristic_initialize(self) -> None:
        vectorizer = ParameterVectorizer(self.proxy.trainable_named_parameters())
        direction = vectorizer.random_direction(self.config.query_seed + 999, device="cpu")
        vectorizer.add_(direction, alpha=self.config.probe_eta * 0.25)

    def _run_probe(self) -> None:
        if self.config.probe_budget <= 0 or self.config.init != "steer":
            if self.config.init == "heuristic" and not self.state.extra.get("init_applied"):
                self._heuristic_initialize()
                self.state.extra["init_applied"] = True
            if self.config.method in {"lora_steer_spwr_pf", "lora_steer_spwr_pf_tk", "lora_steer_strap"}:
                if self.config.method == "lora_steer_spwr_pf":
                    self.state.stage = "spwr_pf"
                else:
                    self.state.stage = "spwr_pf_tk"
            else:
                self.state.stage = "fit"
            self.state.step = 0
            self._save()
            return
        probe_prompts = self._select_prompts(self.config.probe_budget, "probe")
        prober = CacheAwareAntitheticProber(
            self.proxy,
            self.oracle,
            ProbeConfig(
                budget=self.config.probe_budget,
                batch_size=self.config.probe_batch_size,
                directions_per_batch=self.config.probe_directions,
                sigma=self.config.probe_sigma,
                eta=self.config.probe_eta,
                seed=self.config.query_seed + 333,
            ),
        )
        probe_state = ProbeState.from_state_dict(self.payload.get("probe_state", {}))

        def checkpoint_probe(current: ProbeState) -> None:
            self.state.stage = "probe"
            self.state.step = current.batch_index
            self.state.extra["probe_snr"] = current.score_snr
            self._save(probe_state=current.state_dict())

        direction, probe_state = prober.run(
            probe_prompts,
            state=probe_state,
            checkpoint_callback=checkpoint_probe,
        )
        if not self.state.extra.get("init_applied"):
            prober.apply_initialization(direction)
            self.state.extra["init_applied"] = True
        self.state.extra["probe_snr"] = probe_state.score_snr
        if self.config.method == "lora_steer_spwr_pf":
            self.state.stage = "spwr_pf"
        elif self.config.method in {"lora_steer_spwr_pf_tk", "lora_steer_strap"}:
            self.state.stage = "spwr_pf_tk"
        else:
            self.state.stage = "fit"
        self.state.step = 0
        self.state.extra["fit_epoch"] = 0
        self.state.extra["fit_batch"] = 0
        self.payload.pop("probe_state", None)
        self._save()

    def _fit_counts(self) -> tuple[int, int]:
        remaining = max(0, self.config.total_budget - self.config.probe_budget)
        # Paper Alg.1 / §Query Accounting: carve remaining budget into FVCCD fit
        # then SPWR refine on *fresh* prompts. Requires a unique train pool of
        # size >= total_budget (see seed_prompt_pool / sequential_selection).
        # SPWR-v2 / SPWR-RC keep the same victim-call split, but locally replay the cache.
        if self.config.method in {
            "lora_steer_spwr",
            "lora_steer_spwr_v2",
            "lora_steer_spwr_rc",
            "lora_steer_spwr_pf",
            "lora_steer_spwr_pf_tk",
            "lora_steer_strap",
            "spwr",
            "negative_hybrid_base_anchor",
        }:
            fit = int(round(remaining * self.config.fit_fraction))
            refine = remaining - fit
            return fit, refine
        return remaining, 0

    def _collect_all_cache(
        self,
        fit_count: int,
        refine_count: int,
        *,
        refine_stage: str = "spwr_v2",
    ) -> tuple[list[str], list]:
        """Replay probe+fit+target responses without new victim calls (same logical IDs)."""
        from lorasteer.oracle.types import OracleResponse

        probe_budget = self.config.probe_budget
        batch_size = max(1, self.config.probe_batch_size)
        probe_prompts = self._select_prompts(probe_budget, "probe")
        probe_logical: list[str] = []
        for batch_index, start in enumerate(range(0, len(probe_prompts), batch_size)):
            width = len(probe_prompts[start : start + batch_size])
            probe_logical.extend(f"probe-{batch_index:04d}-{i:03d}" for i in range(width))
        probe_responses = self.oracle.query(probe_prompts, logical_ids=probe_logical)

        fit_prompts = self._select_prompts(fit_count, "fit", offset=probe_budget)
        fit_responses = self.oracle.query(
            fit_prompts,
            logical_ids=[f"fit-{index:06d}" for index in range(len(fit_prompts))],
        )

        target_prompts = self._select_prompts(
            refine_count,
            refine_stage,
            offset=probe_budget + fit_count,
        )
        target_logical = [f"{refine_stage}-{index:06d}" for index in range(len(target_prompts))]
        target_responses = self.oracle.query(target_prompts, logical_ids=target_logical)

        prompts = list(probe_prompts) + list(fit_prompts) + list(target_prompts)
        responses: list[OracleResponse] = list(probe_responses) + list(fit_responses) + list(target_responses)
        return prompts, responses

    def _train_fit(self) -> None:
        fit_count, _ = self._fit_counts()
        prompts = self._select_prompts(fit_count, "fit", offset=self.config.probe_budget)
        logical = [f"fit-{index:06d}" for index in range(len(prompts))]
        responses = self.oracle.query(prompts, logical_ids=logical)
        train_config = self.config.train
        objective = self.config.objective
        if self.config.keep_objective or self.config.honor_objective:
            pass
        elif self.config.method in {"same_base_kd", "random_kd", "active_kd"}:
            objective = "candidate_kd"
        elif self.config.method in {
            "kd_pairwise",
            "active_kd_pairwise",
            "lora_steer_pairwise",
            "lora_steer_spwr_rc",
        }:
            # SPWR-RC Stage A: strongest pairwise ranking checkpoint.
            objective = "pairwise"
        elif self.config.method in {"active_residual_pairwise", "active_kd_residual_pairwise"}:
            # Stage-1 Active KD scaffold; residual pairwise runs inside DistillationTrainer.
            objective = "candidate_kd"
        elif self.config.method == "kd_listwise":
            objective = "listwise"
        _assert_objective_has_signal(objective, responses)
        train_config = TrainConfig(**{**train_config.__dict__, "objective": objective})
        trainer = DistillationTrainer(self.proxy, train_config)
        if "fit_trainer" in self.payload:
            trainer.load_state_dict(self.payload["fit_trainer"])
        start_epoch = int(self.state.extra.get("fit_epoch", 0))
        start_batch = int(self.state.extra.get("fit_batch", 0))

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "fit"
            self.state.step = step
            self.state.metrics.update({f"fit_{key}": value for key, value in metrics.items()})
            # fit_* from the trainer is last-batch only (often batch_size=1). Track
            # running mean / EMA so seed comparisons are not dominated by one prompt.
            loss = metrics.get("total", metrics.get("fvccd"))
            if loss is not None and loss == loss:  # finite
                n = int(self.state.extra.get("fit_loss_count", 0)) + 1
                mean = float(self.state.extra.get("fit_loss_mean", 0.0))
                mean = mean + (float(loss) - mean) / n
                ema = float(self.state.extra.get("fit_loss_ema", float(loss)))
                ema = 0.99 * ema + 0.01 * float(loss) if n > 1 else float(loss)
                self.state.extra["fit_loss_count"] = n
                self.state.extra["fit_loss_mean"] = mean
                self.state.extra["fit_loss_ema"] = ema
                self.state.metrics["fit_total_mean"] = mean
                self.state.metrics["fit_total_ema"] = ema
            self.state.extra["fit_epoch"] = epoch
            self.state.extra["fit_batch"] = next_batch
            if step % self.config.checkpoint_every_steps == 0:
                self._save(fit_trainer=trainer.state_dict())

        trainer.fit(
            prompts,
            responses,
            callback=callback,
            start_epoch=start_epoch,
            start_batch=start_batch,
            shuffle_seed=self.config.query_seed + 1000,
        )
        total_epochs = int(train_config.epochs) + max(0, int(getattr(train_config, "residual_epochs", 0)))
        self.state.extra["fit_epoch"] = total_epochs
        self.state.extra["fit_batch"] = 0
        if self.config.method == "negative_hybrid_base_anchor":
            self.state.stage = "negative"
        elif self.config.method == "lora_steer_spwr_rc":
            self.state.stage = "spwr_rc"
        elif self._fit_counts()[1] > 0:
            self.state.stage = (
                "spwr_v2" if self.config.method == "lora_steer_spwr_v2" else "spwr"
            )
        else:
            self.state.stage = "complete"
        self.state.step = 0
        self.payload.pop("fit_trainer", None)
        self._save()

    def _train_dual_shared_fit(
        self,
        prompts: Sequence[str],
        responses: Sequence,
    ) -> None:
        """Warm-start the proxy with ``config.train`` before DSF specialists."""
        if self.state.extra.get("dual_shared_done") and "dual_shared_state" in self.payload:
            self.proxy.load_adapter_state_dict(self.payload["dual_shared_state"])
            return
        train_config = TrainConfig(**self.config.train.__dict__)
        trainer = DistillationTrainer(self.proxy, train_config)
        if "dual_shared_trainer" in self.payload:
            trainer.load_state_dict(self.payload["dual_shared_trainer"])
        start_epoch = int(self.state.extra.get("dual_shared_epoch", 0))
        start_batch = int(self.state.extra.get("dual_shared_batch", 0))

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "fit"
            self.state.step = step
            self.state.metrics.update({f"dual_shared_{key}": value for key, value in metrics.items()})
            self.state.extra["dual_phase"] = "shared"
            self.state.extra["dual_shared_epoch"] = epoch
            self.state.extra["dual_shared_batch"] = next_batch
            if step % self.config.checkpoint_every_steps == 0:
                self._save(dual_shared_trainer=trainer.state_dict())

        trainer.fit(
            prompts,
            responses,
            callback=callback,
            start_epoch=start_epoch,
            start_batch=start_batch,
            shuffle_seed=self.config.query_seed + 9041,
        )
        shared_state = {k: v.detach().cpu().clone() for k, v in self.proxy.adapter_state_dict().items()}
        self.state.extra["dual_shared_done"] = True
        self.state.extra["dual_shared_epoch"] = int(train_config.epochs)
        self.state.extra["dual_shared_batch"] = 0
        self.state.extra["dual_phase"] = "shared_done"
        self.payload.pop("dual_shared_trainer", None)
        self._save(dual_shared_state=shared_state)

    def _train_dual_fuse(self) -> None:
        """Train head (+ optional mid) + tail specialists; store fusion artifact."""
        fit_count, _ = self._fit_counts()
        prompts = self._select_prompts(fit_count, "fit", offset=self.config.probe_budget)
        logical = [f"fit-{index:06d}" for index in range(len(prompts))]
        responses = self.oracle.query(prompts, logical_ids=logical)
        df = self.config.dual_fuse
        base_train = self.config.train

        def _cpu_state() -> dict[str, torch.Tensor]:
            return {k: v.detach().cpu().clone() for k, v in self.proxy.adapter_state_dict().items()}

        shared_n, spec_n = dsf_cache_split(len(prompts), self.config.fit_fraction)
        self.state.metrics["dsf_shared_count"] = float(shared_n)
        self.state.metrics["dsf_spec_count"] = float(spec_n)
        self.state.metrics["dsf_fit_fraction"] = float(self.config.fit_fraction)
        if shared_n > 0:
            order = list(range(len(prompts)))
            random.Random(self.config.query_seed + 9041).shuffle(order)
            prompts = [prompts[i] for i in order]
            responses = [responses[i] for i in order]
            self._train_dual_shared_fit(prompts[:shared_n], responses[:shared_n])
            prompts = prompts[shared_n:]
            responses = responses[shared_n:]
            assert len(prompts) == spec_n

        init_state = _cpu_state()
        expert_states: dict[str, dict[str, torch.Tensor]] = {}
        ablation = str(getattr(df, "ablation", "dsf")).lower()
        phase_order = ["head"]
        if int(df.mid_epochs) > 0 or ablation in {"same_fvccd", "same_pairwise"}:
            phase_order.append("mid")
        phase_order.append("tail")

        self._record_dsf_grad_cosines(prompts, responses, init_state, phase_order)

        if ablation == "combined_single":
            self._train_combined_specialists(prompts, responses, init_state)
            return

        seed_off = {"head": 1100, "mid": 1650, "tail": 2200}

        for name in phase_order:
            state_key = f"dual_{name}_state"
            trainer_key = f"dual_{name}_trainer"
            # Completed phase: state saved and trainer checkpoint cleared.
            if state_key in self.payload and trainer_key not in self.payload:
                expert_states[name] = self.payload[state_key]
                continue

            cfg = dsf_specialist_train_config(df, name, base_train)
            self.proxy.load_adapter_state_dict(init_state)
            trainer = DistillationTrainer(self.proxy, cfg)
            if trainer_key in self.payload and self.state.extra.get("dual_phase") == name:
                trainer.load_state_dict(self.payload[trainer_key])
                start_epoch = int(self.state.extra.get("fit_epoch", 0))
                start_batch = int(self.state.extra.get("fit_batch", 0))
            else:
                start_epoch, start_batch = 0, 0
                self.state.extra["fit_epoch"] = 0
                self.state.extra["fit_batch"] = 0

            def make_cb(phase: str, tr: DistillationTrainer):
                def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
                    self.state.stage = "fit"
                    self.state.step = step
                    self.state.metrics.update({f"dual_{phase}_{key}": value for key, value in metrics.items()})
                    self.state.extra["dual_phase"] = phase
                    self.state.extra["fit_epoch"] = epoch
                    self.state.extra["fit_batch"] = next_batch
                    if step % self.config.checkpoint_every_steps == 0:
                        payload = {"dual_init": init_state, f"dual_{phase}_trainer": tr.state_dict()}
                        for en, es in expert_states.items():
                            payload[f"dual_{en}_state"] = es
                        self._save(**payload)

                return callback

            trainer.fit(
                prompts,
                responses,
                callback=make_cb(name, trainer),
                start_epoch=start_epoch,
                start_batch=start_batch,
                shuffle_seed=self.config.query_seed + seed_off[name],
            )
            state = _cpu_state()
            expert_states[name] = state
            self.payload.pop(trainer_key, None)
            save_kw = {"dual_init": init_state, state_key: state}
            for en, es in expert_states.items():
                save_kw[f"dual_{en}_state"] = es
            self._save(**save_kw)
            self.state.extra["fit_epoch"] = 0
            self.state.extra["fit_batch"] = 0

        head_state = expert_states["head"]
        self.proxy.load_adapter_state_dict(head_state)
        wh, wm, wt = df.resolved_weights()
        artifact = {
            "method": "active_dual_fuse",
            "ablation": str(getattr(df, "ablation", "dsf")),
            "expert_states": expert_states,
            "expert_names": list(expert_states.keys()),
            "rho": float(df.rho),
            "w_head": float(wh),
            "w_mid": float(wm),
            "w_tail": float(wt),
            "fuse_mode": str(df.fuse_mode),
            "safe_gamma": float(df.safe_gamma),
        }
        self.state.metrics["dual_rho"] = float(df.rho)
        self.state.metrics["dual_w_head"] = float(wh)
        self.state.metrics["dual_w_mid"] = float(wm)
        self.state.metrics["dual_w_tail"] = float(wt)
        self.state.metrics["n_specialists"] = float(len(expert_states))
        self.state.metrics["dual_ablation"] = {
            "dsf": 0.0,
            "same_fvccd": 1.0,
            "same_pairwise": 3.0,
            "combined_single": 2.0,
        }.get(str(getattr(df, "ablation", "dsf")).lower(), 0.0)
        self.state.extra["dual_phase"] = "done"
        total_ep = int(df.head_epochs) + int(df.tail_epochs) + max(0, int(df.mid_epochs))
        self.state.extra["fit_epoch"] = total_ep
        self.state.extra["fit_batch"] = 0
        for name in ("head", "mid", "tail"):
            self.payload.pop(f"dual_{name}_trainer", None)
        self.payload["dual_fuse_artifact"] = artifact
        self.state.stage = "complete"
        self.state.step = 0
        self._save(dual_fuse_artifact=artifact)

    def _record_dsf_grad_cosines(
        self,
        prompts: Sequence[str],
        responses: Sequence,
        init_state: dict[str, torch.Tensor],
        phase_order: Sequence[str],
    ) -> None:
        """One-batch specialist gradient cosines at the shared initialization."""
        if not prompts or "dsf_cos_head_mid" in self.state.metrics:
            return
        try:
            n = min(4, len(prompts), self.config.train.batch_size or 4)
            self.proxy.load_adapter_state_dict(init_state)
            encoded = self.proxy.encode(list(prompts[:n]))
            logits = self.proxy.next_token_logits(encoded, no_grad=False).float()
            teacher = collate_responses(list(responses[:n]), logits.device)
            params = list(self.proxy.trainable_parameters())
            grads: dict[str, torch.Tensor] = {}
            for name in phase_order:
                cfg = dsf_specialist_train_config(self.config.dual_fuse, name, self.config.train)
                loss = kd_loss_from_train_config(cfg, logits, teacher).total
                if not torch.isfinite(loss):
                    continue
                g_list = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                pieces = []
                for p, g in zip(params, g_list):
                    if g is None:
                        pieces.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
                    else:
                        pieces.append(g.detach().float().reshape(-1))
                grads[name] = torch.cat(pieces)
            names = [n for n in phase_order if n in grads]
            for i, left in enumerate(names):
                for right in names[i + 1 :]:
                    a, b = grads[left], grads[right]
                    denom = a.norm() * b.norm()
                    cos = float((a @ b / denom).item()) if float(denom) > 1e-12 else 0.0
                    self.state.metrics[f"dsf_cos_{left}_{right}"] = cos
                    self.state.metrics[f"dsf_conflict_{left}_{right}"] = float(cos < 0.0)
            self.proxy.load_adapter_state_dict(init_state)
        except Exception:
            self.proxy.load_adapter_state_dict(init_state)

    def _train_combined_specialists(
        self,
        prompts: Sequence[str],
        responses: Sequence,
        init_state: dict[str, torch.Tensor],
    ) -> None:
        """Single adapter trained on the sum of DSF specialist losses."""
        df = self.config.dual_fuse
        specs = [
            dsf_specialist_train_config(df, name, self.config.train)
            for name in ("head", "mid", "tail")
        ]
        self.proxy.load_adapter_state_dict(init_state)
        trainer = DistillationTrainer(self.proxy, specs[0])
        if "dual_combined_trainer" in self.payload and self.state.extra.get("dual_phase") == "combined":
            trainer.load_state_dict(self.payload["dual_combined_trainer"])
            start_epoch = int(self.state.extra.get("fit_epoch", 0))
            start_batch = int(self.state.extra.get("fit_batch", 0))
        else:
            start_epoch, start_batch = 0, 0

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "fit"
            self.state.step = step
            self.state.metrics.update({f"dual_combined_{key}": value for key, value in metrics.items()})
            self.state.extra["dual_phase"] = "combined"
            self.state.extra["fit_epoch"] = epoch
            self.state.extra["fit_batch"] = next_batch
            if step % self.config.checkpoint_every_steps == 0:
                self._save(dual_init=init_state, dual_combined_trainer=trainer.state_dict())

        trainer.fit_sum_specialists(
            prompts,
            responses,
            specs,
            callback=callback,
            start_epoch=start_epoch,
            start_batch=start_batch,
            shuffle_seed=self.config.query_seed + 3300,
        )
        state = {k: v.detach().cpu().clone() for k, v in self.proxy.adapter_state_dict().items()}
        artifact = {
            "method": "active_dual_fuse",
            "ablation": "combined_single",
            "expert_states": {"head": state, "tail": state},
            "expert_names": ["head", "tail"],
            "rho": 0.0,
            "w_head": 1.0,
            "w_mid": 0.0,
            "w_tail": 0.0,
            "fuse_mode": "fixed",
            "safe_gamma": float(df.safe_gamma),
        }
        self.state.metrics["dual_ablation"] = 2.0
        self.state.metrics["dual_w_head"] = 1.0
        self.state.metrics["n_specialists"] = 1.0
        self.state.extra["dual_phase"] = "done"
        self.payload.pop("dual_combined_trainer", None)
        self.payload["dual_fuse_artifact"] = artifact
        self.state.stage = "complete"
        self.state.step = 0
        self._save(dual_fuse_artifact=artifact)

    def _train_spwr(self) -> None:
        # Paper: remaining calls use *fresh* fitting prompts for Eq. (SPWR).
        fit_count, refine_count = self._fit_counts()
        prompts = self._select_prompts(
            refine_count,
            "spwr",
            offset=self.config.probe_budget + fit_count,
        )
        logical = [f"spwr-{index:06d}" for index in range(len(prompts))]
        responses = self.oracle.query(prompts, logical_ids=logical)
        trainer = SPWRTrainer(self.proxy, self.config.spwr)
        if "spwr_trainer" in self.payload:
            trainer.load_state_dict(self.payload["spwr_trainer"])
        start_epoch = int(self.state.extra.get("spwr_epoch", 0))
        start_batch = int(self.state.extra.get("spwr_batch", 0))

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "spwr"
            self.state.step = step
            self.state.metrics.update({f"spwr_{key}": value for key, value in metrics.items()})
            self.state.extra["spwr_epoch"] = epoch
            self.state.extra["spwr_batch"] = next_batch
            if step % self.config.checkpoint_every_steps == 0:
                self._save(spwr_trainer=trainer.state_dict())

        trainer.fit(
            prompts,
            responses,
            callback=callback,
            start_epoch=start_epoch,
            start_batch=start_batch,
            shuffle_seed=self.config.query_seed + 2000,
        )
        self.state.stage = "complete"
        self.state.extra["spwr_epoch"] = self.config.spwr.epochs
        self.state.extra["spwr_batch"] = 0
        self.payload.pop("spwr_trainer", None)
        self._save()

    def _train_spwr_v2(self) -> None:
        fit_count, refine_count = self._fit_counts()
        # Consume/ensure fresh target queries first (same budget accounting as SPWR-v1).
        target_prompts = self._select_prompts(
            refine_count,
            "spwr_v2",
            offset=self.config.probe_budget + fit_count,
        )
        self.oracle.query(
            target_prompts,
            logical_ids=[f"spwr_v2-{index:06d}" for index in range(len(target_prompts))],
        )
        prompts, responses = self._collect_all_cache(fit_count, refine_count, refine_stage="spwr_v2")
        trainer = SPWRV2Trainer(self.proxy, self.config.spwr_v2)
        if "spwr_v2_trainer" in self.payload:
            trainer.load_state_dict(self.payload["spwr_v2_trainer"])
        start_epoch = int(self.state.extra.get("spwr_v2_epoch", 0))
        start_batch = int(self.state.extra.get("spwr_v2_batch", 0))

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "spwr_v2"
            self.state.step = step
            self.state.metrics.update({f"spwr_v2_{key}": value for key, value in metrics.items()})
            self.state.extra["spwr_v2_epoch"] = epoch
            self.state.extra["spwr_v2_batch"] = next_batch
            if step % self.config.checkpoint_every_steps == 0:
                self._save(spwr_v2_trainer=trainer.state_dict())

        trainer.fit(
            prompts,
            responses,
            callback=callback,
            start_epoch=start_epoch,
            start_batch=start_batch,
            shuffle_seed=self.config.query_seed + 2500,
        )
        self.state.stage = "complete"
        self.state.extra["spwr_v2_epoch"] = self.config.spwr_v2.epochs
        self.state.extra["spwr_v2_batch"] = 0
        self.payload.pop("spwr_v2_trainer", None)
        self._save()

    def _train_spwr_rc(self) -> None:
        fit_count, refine_count = self._fit_counts()
        # Consume remaining victim budget on fresh prompts (may be 0 when fit_fraction=1).
        if refine_count > 0:
            target_prompts = self._select_prompts(
                refine_count,
                "spwr_rc",
                offset=self.config.probe_budget + fit_count,
            )
            self.oracle.query(
                target_prompts,
                logical_ids=[f"spwr_rc-{index:06d}" for index in range(len(target_prompts))],
            )
        prompts, responses = self._collect_all_cache(
            fit_count, refine_count, refine_stage="spwr_rc"
        )
        trainer = SPWRRCTrainer(self.proxy, self.config.spwr_rc)
        if "spwr_rc_trainer" in self.payload:
            trainer.load_state_dict(self.payload["spwr_rc_trainer"])
        start_epoch = int(self.state.extra.get("spwr_rc_epoch", 0))
        start_batch = int(self.state.extra.get("spwr_rc_batch", 0))

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "spwr_rc"
            self.state.step = step
            self.state.metrics.update({f"spwr_rc_{key}": value for key, value in metrics.items()})
            self.state.extra["spwr_rc_epoch"] = epoch
            self.state.extra["spwr_rc_batch"] = next_batch
            if step % self.config.checkpoint_every_steps == 0:
                self._save(spwr_rc_trainer=trainer.state_dict())

        trainer.fit(
            prompts,
            responses,
            callback=callback,
            start_epoch=start_epoch,
            start_batch=start_batch,
            shuffle_seed=self.config.query_seed + 2600,
        )
        self.state.stage = "complete"
        self.state.extra["spwr_rc_epoch"] = self.config.spwr_rc.epochs
        self.state.extra["spwr_rc_batch"] = 0
        self.state.extra["spwr_rc_beta"] = float(trainer.beta)
        self.state.metrics["spwr_rc_beta"] = float(trainer.beta)
        self.payload.pop("spwr_rc_trainer", None)
        self._save()

    def _train_spwr_pf(self) -> None:
        fit_count, refine_count = self._fit_counts()
        # Consume remaining victim budget (matched to pairwise); PF is local on the cache.
        if refine_count > 0:
            target_prompts = self._select_prompts(
                refine_count,
                "spwr_pf",
                offset=self.config.probe_budget + fit_count,
            )
            self.oracle.query(
                target_prompts,
                logical_ids=[f"spwr_pf-{index:06d}" for index in range(len(target_prompts))],
            )
        # Ensure fit prompts are queried even when we skipped the fit stage.
        if fit_count > 0:
            fit_prompts = self._select_prompts(fit_count, "fit", offset=self.config.probe_budget)
            self.oracle.query(
                fit_prompts,
                logical_ids=[f"fit-{index:06d}" for index in range(len(fit_prompts))],
            )
        prompts, responses = self._collect_all_cache(
            fit_count, refine_count, refine_stage="spwr_pf"
        )
        trainer = SPWRPFTrainer(self.proxy, self.config.spwr_pf)
        if "spwr_pf_trainer" in self.payload:
            trainer.load_state_dict(self.payload["spwr_pf_trainer"])

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "spwr_pf"
            self.state.step = step
            self.state.metrics.update({f"spwr_pf_{key}": value for key, value in metrics.items()})
            self.state.extra["spwr_pf_step"] = step
            if step % max(1, self.config.checkpoint_every_steps) == 0:
                self._save(spwr_pf_trainer=trainer.state_dict())

        metrics = trainer.fit(
            prompts,
            responses,
            callback=callback,
            shuffle_seed=self.config.query_seed + 2700,
        )
        artifact = trainer.export_artifact()
        # Persist artifact without bulky expert tensors in metrics; keep in payload/extra path via checkpoint.
        self.state.extra["spwr_pf_ref"] = trainer.ref_name
        self.state.extra["spwr_pf_kappa"] = float(trainer.kappa)
        self.state.extra["spwr_pf_stopped_early"] = bool(trainer.stopped_early)
        self.state.extra["spwr_pf_repair_enabled"] = bool(trainer.repair_enabled)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.state.metrics[f"spwr_pf_{key}"] = float(value)
        diag = trainer.diagnostics
        for key in ("delta_a1_oracle", "delta_ak_oracle", "repairable_frac", "oracle_a1", "oracle_ak"):
            if key in diag and isinstance(diag[key], (int, float)):
                self.state.metrics[f"spwr_pf_{key}"] = float(diag[key])
        if "repair_skip" in diag:
            self.state.metrics["spwr_pf_repair_skip"] = str(diag["repair_skip"])
            self.state.extra["spwr_pf_repair_skip"] = str(diag["repair_skip"])
        if "gate_fail_detail" in diag:
            self.state.extra["spwr_pf_gate_fail"] = diag["gate_fail_detail"]
        if "gate_pi0_used" in diag:
            self.state.metrics["spwr_pf_gate_pi0"] = float(diag["gate_pi0_used"])
        if "gate_curve_best" in diag and isinstance(diag["gate_curve_best"], dict):
            best = diag["gate_curve_best"]
            for k in ("lcb", "precision", "coverage"):
                if k in best and isinstance(best[k], (int, float)):
                    self.state.metrics[f"spwr_pf_gate_best_{k}"] = float(best[k])
        self.state.stage = "complete"
        self.payload["spwr_pf_artifact"] = artifact
        self.payload.pop("spwr_pf_trainer", None)
        self._save(spwr_pf_artifact=artifact)

    def _train_spwr_pf_tk(self) -> None:
        fit_count, refine_count = self._fit_counts()
        if refine_count > 0:
            target_prompts = self._select_prompts(
                refine_count,
                "spwr_pf_tk",
                offset=self.config.probe_budget + fit_count,
            )
            self.oracle.query(
                target_prompts,
                logical_ids=[f"spwr_pf_tk-{index:06d}" for index in range(len(target_prompts))],
            )
        if fit_count > 0:
            fit_prompts = self._select_prompts(fit_count, "fit", offset=self.config.probe_budget)
            self.oracle.query(
                fit_prompts,
                logical_ids=[f"fit-{index:06d}" for index in range(len(fit_prompts))],
            )
        prompts, responses = self._collect_all_cache(
            fit_count, refine_count, refine_stage="spwr_pf_tk"
        )
        trainer = SPWRPFTKTrainer(self.proxy, self.config.spwr_pf_tk)
        if "spwr_pf_tk_trainer" in self.payload:
            trainer.load_state_dict(self.payload["spwr_pf_tk_trainer"])

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "spwr_pf_tk"
            self.state.step = step
            self.state.metrics.update({f"spwr_pf_tk_{key}": value for key, value in metrics.items()})
            self.state.extra["spwr_pf_tk_step"] = step
            if step % max(1, self.config.checkpoint_every_steps) == 0:
                self._save(spwr_pf_tk_trainer=trainer.state_dict())

        metrics = trainer.fit(
            prompts,
            responses,
            callback=callback,
            shuffle_seed=self.config.query_seed + 2800,
        )
        artifact = trainer.export_artifact()
        self.state.extra["spwr_pf_tk_ref"] = trainer.ref_name
        self.state.extra["spwr_pf_tk_kappa"] = float(trainer.kappa)
        self.state.extra["spwr_pf_tk_swap_enabled"] = bool(trainer.swap_enabled)
        self.state.extra["spwr_pf_tk_swap_mode"] = str(getattr(trainer, "swap_mode", "off"))
        self.state.extra["spwr_pf_tk_winner_enabled"] = bool(trainer.winner_enabled)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.state.metrics[f"spwr_pf_tk_{key}"] = float(value)
        diag = trainer.diagnostics
        for key in (
            "union_recall",
            "union_lift",
            "oracle_swap_lift",
            "topk_R_mean",
            "swap_val_beneficial",
            "swap_val_harmful",
            "swap_val_accepted",
            "swap_val_d_top1",
            "swap_val_d_top3",
            "swap_val_d_top5",
            "swap_val_d_top10",
            "swap_pi_insert",
            "swap_pi_remove",
            "swap_pi_margin",
            "winner_val_lcb",
        ):
            if key in diag and isinstance(diag[key], (int, float)):
                self.state.metrics[f"spwr_pf_tk_{key}"] = float(diag[key])
        for key in ("stop_reason", "swap_skip", "winner_skip", "swap_mode", "swap_pi_greedy_skip"):
            if key in diag and diag[key] is not None:
                self.state.extra[f"spwr_pf_tk_{key}"] = diag[key]
        self.state.stage = "complete"
        self.payload["spwr_pf_tk_artifact"] = artifact
        self.payload.pop("spwr_pf_tk_trainer", None)
        self._save(spwr_pf_tk_artifact=artifact)

    def _negative_config(self) -> ResidualRefinementConfig:
        method = self.config.method
        presets = {
            "negative_candidate_gain": dict(lambda_residual=1.0, lambda_boundary=0.005, use_gain=True, gain_min=0.5, gain_max=1.8),
            "negative_tight_gain": dict(lambda_residual=1.0, lambda_boundary=0.005, use_gain=True, gain_min=0.8, gain_max=1.3),
            "negative_winner_only": dict(lambda_residual=1.0, lambda_winner=0.1, use_gain=True, gain_min=0.8, gain_max=1.3),
            "negative_gain_only": dict(lambda_residual=1.0, use_gain=True, freeze_adapter=True, gain_min=0.5, gain_max=1.8),
            "negative_full_base_anchor": dict(lambda_residual=1.0, lambda_base_anchor=1.0, use_gain=False),
            "negative_hybrid_base_anchor": dict(lambda_residual=0.0, lambda_winner=0.1, lambda_base_anchor=1.0, lambda_reg=0.5, use_gain=False),
        }
        values = {**presets.get(method, {}), **self.config.negative}
        return ResidualRefinementConfig(**values)

    def _train_negative(self) -> None:
        fit_count, refine_count = self._fit_counts()
        if self.config.method != "negative_hybrid_base_anchor":
            refine_count = max(0, self.config.total_budget - self.config.probe_budget)
            fit_count = 0
        prompts = self._select_prompts(refine_count, "negative", offset=self.config.probe_budget + fit_count)
        responses = self.oracle.query(prompts, logical_ids=[f"negative-{index:06d}" for index in range(len(prompts))])
        trainer = ResidualRefinementTrainer(self.proxy, self._negative_config())
        if "negative_trainer" in self.payload:
            trainer.load_state_dict(self.payload["negative_trainer"])
        start_epoch = int(self.state.extra.get("negative_epoch", 0))
        start_batch = int(self.state.extra.get("negative_batch", 0))

        def callback(step: int, metrics: dict[str, float], epoch: int, next_batch: int) -> None:
            self.state.stage = "negative"
            self.state.step = step
            self.state.metrics.update({f"negative_{key}": value for key, value in metrics.items()})
            self.state.extra["negative_epoch"] = epoch
            self.state.extra["negative_batch"] = next_batch
            if step % self.config.checkpoint_every_steps == 0:
                self._save(negative_trainer=trainer.state_dict())

        trainer.fit(
            prompts, responses, callback=callback, start_epoch=start_epoch, start_batch=start_batch,
            shuffle_seed=self.config.query_seed + 3000,
        )
        self.state.stage = "complete"
        self.payload.pop("negative_trainer", None)
        self._save()

    def _run_zeroth_order(self) -> None:
        prompts = self._select_prompts(self.config.total_budget, "zeroth_order")
        attack = ZerothOrderAttack(
            self.proxy,
            self.oracle,
            ZerothOrderConfig(
                budget=self.config.total_budget,
                batch_size=self.config.probe_batch_size,
                directions=self.config.probe_directions,
                sigma=self.config.probe_sigma,
                lr=float(self.config.zo_lr),
                seed=self.config.query_seed,
            ),
        )

        def callback(round_index: int) -> None:
            self.state.stage = "zeroth_order"
            self.state.step = round_index
            self._save()

        attack.run(prompts, callback=callback, start_round=int(self.state.step))
        self.state.stage = "complete"
        self._save()

    def run(self) -> RunState:
        if self.checkpoint.is_done():
            return self.state
        if self.config.method == "standard_zeroth_order":
            if self.state.stage != "complete":
                self._run_zeroth_order()
        elif self.config.method.startswith("negative_"):
            if self.state.stage in {"init", "probe"}:
                self._run_probe()
                if self.config.method != "negative_hybrid_base_anchor":
                    self.state.stage = "negative"
                    self._save()
            if self.state.stage == "fit":
                self._train_fit()
            if self.state.stage == "negative":
                self._train_negative()
        else:
            if self.state.stage in {"init", "probe"}:
                self._run_probe()
            if self.state.stage == "fit":
                if self.config.method == "active_dual_fuse":
                    self._train_dual_fuse()
                else:
                    self._train_fit()
            if self.state.stage == "spwr":
                self._train_spwr()
            if self.state.stage == "spwr_v2":
                self._train_spwr_v2()
            if self.state.stage == "spwr_rc":
                self._train_spwr_rc()
            if self.state.stage == "spwr_pf":
                self._train_spwr_pf()
            if self.state.stage == "spwr_pf_tk":
                self._train_spwr_pf_tk()
        self.state.stage = "complete"
        self.state.victim_calls = self.oracle.calls
        return self.state
