"""SPWR-PF: selective Pareto fusion over an OOF expert bank."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.oracle.types import OracleResponse

from .common import TeacherBatch, collate_responses
from .spwr_pf_losses import (
    agreement_from_logits,
    cal_loss,
    cal_loss_from_probs,
    fit_l1_logistic,
    fit_l1_multinomial,
    alt_challenger_consensus,
    gate_features_from_experts,
    mix_probs,
    predict_logistic,
    safe_rho,
    wilson_lcb,
)
from .trainer import DistillationTrainer, TrainConfig


@dataclass
class ExpertSpec:
    name: str
    objective: str = "pairwise"
    rank_weight: float = 1.0
    score_weight: float = 1.0


@dataclass
class SPWRPFConfig:
    api_mode: str = "G"
    exposure_k: int = 10
    batch_size: int = 8
    expert_epochs: int = 2
    expert_lr: float = 1e-4
    oof_folds: int = 3
    experts: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"name": "plain", "objective": "fvccd", "rank_weight": 0.0},
            {"name": "lowpair", "objective": "pairwise", "rank_weight": 0.05},
            {"name": "midpair", "objective": "pairwise", "rank_weight": 0.2},
            {"name": "alt_listwise", "objective": "listwise", "rank_weight": 0.2},
        ]
    )
    temperature_lo: float = 0.25
    temperature_hi: float = 4.0
    temperature_steps: int = 24
    gamma_safe: float = 0.05
    kappa_grid: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    eta_l2: float = 1e-3
    enable_repair: bool = True
    gate_l1: float = 0.02
    # Precision π₀ is fixed; do not cascade to weaker targets (corruption risk).
    gate_precision_targets: list[float] = field(default_factory=lambda: [0.80])
    gate_precision_lcb: float = 0.80  # kept for backward-compat; overridden by targets[0]
    gate_min_coverage: float = 0.02  # sparse high-precision OK; does not raise corruption
    gate_val_fraction: float = 0.25  # nested holdout for τ selection
    gate_require_consensus: bool = True
    gate_min_alt_agree: int = 2
    gate_min_empirical_precision: float = 0.80  # hard floor in addition to Wilson LCB
    selector_l1: float = 0.02
    selector_confidence: float = 0.80
    repair_alpha_grid: list[float] = field(default_factory=lambda: [0.5, 0.75, 1.0])
    min_expert_repair_support: int = 20
    oracle_delta_top1: float = 0.005
    oracle_delta_topk: float = 0.01
    mode: str = "full"  # full | safe_only | oracle_diag
    leave_reference_adapter: bool = True


def _move_teacher(teacher: TeacherBatch, device) -> TeacherBatch:
    return TeacherBatch(
        token_ids=teacher.token_ids.to(device),
        scores=teacher.scores.to(device),
        mask=teacher.mask.to(device),
        winner_ids=teacher.winner_ids.to(device),
    )


def _row_cal(logits_1d: torch.Tensor, response: OracleResponse, beta: float, api_mode: str) -> float:
    teacher = collate_responses([response], torch.device("cpu"))
    return float(cal_loss(logits_1d.unsqueeze(0) * float(beta), teacher, mode=api_mode, beta=1.0).cpu())


class SPWRPFTrainer:
    """Build OOF expert bank, safe fusion, and selective repair routing."""

    def __init__(self, backend: LanguageModelBackend, config: SPWRPFConfig):
        self.backend = backend
        self.config = config
        self.init_state = {n: p.detach().clone() for n, p in backend.trainable_named_parameters()}
        self.expert_specs = [ExpertSpec(**e) for e in config.experts]
        self.expert_states: dict[str, dict[str, torch.Tensor]] = {}
        self.betas: dict[str, float] = {}
        self.ref_name: str = self.expert_specs[0].name
        self.eta: dict[str, float] = {}
        self.kappa: float = 0.0
        self.gate_w: torch.Tensor | None = None
        self.gate_b: torch.Tensor | None = None
        self.gate_tau: float = 1.0
        self.gate_mu: list[float] | None = None
        self.gate_std: list[float] | None = None
        self.repair_enabled: bool = False
        self.selector_names: list[str] = []
        self.selector_W: torch.Tensor | None = None
        self.selector_b: torch.Tensor | None = None
        self.alpha_star: dict[str, float] = {}
        self.diagnostics: dict[str, Any] = {}
        self.stopped_early: bool = False

    def _snapshot(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in self.backend.trainable_named_parameters()}

    def _load(self, state: dict[str, torch.Tensor]) -> None:
        for n, p in self.backend.trainable_named_parameters():
            p.data.copy_(state[n].to(p.device, dtype=p.dtype))

    def _spec_train_config(self, spec: ExpertSpec) -> TrainConfig:
        return TrainConfig(
            lr=self.config.expert_lr,
            batch_size=self.config.batch_size,
            epochs=self.config.expert_epochs,
            temperature=1.0,
            objective=spec.objective,
            rank_weight=float(spec.rank_weight),
            score_weight=float(spec.score_weight),
        )

    def _train_expert(
        self,
        spec: ExpertSpec,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        *,
        indices: Sequence[int] | None = None,
        shuffle_seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        self._load(self.init_state)
        if indices is None:
            sub_p, sub_r = list(prompts), list(responses)
        else:
            sub_p = [prompts[i] for i in indices]
            sub_r = [responses[i] for i in indices]
        DistillationTrainer(self.backend, self._spec_train_config(spec)).fit(
            sub_p, sub_r, shuffle_seed=shuffle_seed
        )
        return self._snapshot()

    @torch.no_grad()
    def _fit_beta(self, prompts, responses, indices: Sequence[int]) -> float:
        if not indices:
            return 1.0
        cfg = self.config
        cached = []
        for start in range(0, len(indices), cfg.batch_size):
            idx = list(indices[start : start + cfg.batch_size])
            enc = self.backend.encode([prompts[i] for i in idx])
            logits = self.backend.next_token_logits(enc, no_grad=True).float().cpu()
            teacher = collate_responses([responses[i] for i in idx], torch.device("cpu"))
            cached.append((logits, teacher))
        best_b, best_kl = 1.0, float("inf")
        for beta in torch.linspace(cfg.temperature_lo, cfg.temperature_hi, cfg.temperature_steps).tolist():
            kl = 0.0
            for logits, teacher in cached:
                kl += float(
                    cal_loss(
                        logits.to(self.backend.device),
                        _move_teacher(teacher, self.backend.device),
                        mode=cfg.api_mode,
                        beta=beta,
                    ).cpu()
                )
            val = kl / max(len(cached), 1)
            if val < best_kl:
                best_kl, best_b = val, float(beta)
        return best_b

    def _build_folds(self, n: int, seed: int) -> list[list[int]]:
        order = list(range(n))
        random.Random(seed + 91).shuffle(order)
        folds = [order[i :: self.config.oof_folds] for i in range(self.config.oof_folds)]
        return [f for f in folds if f]

    def fit(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        *,
        callback: Callable[[int, dict[str, float], int, int], None] | None = None,
        shuffle_seed: int = 0,
        **_kwargs: Any,
    ) -> dict[str, float]:
        n = len(prompts)
        if n != len(responses):
            raise ValueError("prompts/responses mismatch")
        cfg = self.config
        folds = self._build_folds(n, shuffle_seed)
        oof_logits: dict[str, list[torch.Tensor | None]] = {
            spec.name: [None] * n for spec in self.expert_specs
        }
        oof_beta_fold: dict[str, list[float]] = {spec.name: [] for spec in self.expert_specs}
        step = 0
        for fold_i, hold in enumerate(folds):
            train_idx = [i for f in folds if f is not hold for i in f]
            random.Random(shuffle_seed + fold_i).shuffle(train_idx)
            n_cal = max(1, int(0.1 * len(train_idx)))
            cal_idx = train_idx[:n_cal]
            fit_idx = train_idx[n_cal:] or train_idx
            for spec in self.expert_specs:
                state = self._train_expert(
                    spec, prompts, responses, indices=fit_idx, shuffle_seed=shuffle_seed + fold_i * 17
                )
                self._load(state)
                beta = self._fit_beta(prompts, responses, cal_idx)
                oof_beta_fold[spec.name].append(beta)
                self._load(state)
                for start in range(0, len(hold), cfg.batch_size):
                    batch_idx = hold[start : start + cfg.batch_size]
                    enc = self.backend.encode([prompts[i] for i in batch_idx])
                    logits = self.backend.next_token_logits(enc, no_grad=True).float().cpu()
                    for row, index in enumerate(batch_idx):
                        oof_logits[spec.name][index] = logits[row]
                step += 1
                if callback:
                    callback(step, {"fold": float(fold_i)}, fold_i, step)

        prior_beta = {
            name: float(sum(vals) / max(len(vals), 1)) if vals else 1.0
            for name, vals in oof_beta_fold.items()
        }
        oracle = self._compute_oracle(prompts, responses, oof_logits, prior_beta)
        self.diagnostics.update(oracle)
        self.ref_name = oracle["ref_name"]
        d1 = float(oracle["delta_a1_oracle"])
        dk = float(oracle["delta_ak_oracle"])
        if d1 < cfg.oracle_delta_top1 and dk < cfg.oracle_delta_topk:
            self.stopped_early = True
            self.diagnostics["early_stop"] = "oracle_insufficient"
            self._finalize_experts(prompts, responses, shuffle_seed)
            return {"early_stop": 1.0, "delta_a1_oracle": d1, "delta_ak_oracle": dk}

        if cfg.mode == "oracle_diag":
            self._finalize_experts(prompts, responses, shuffle_seed)
            return {"early_stop": 0.0, "delta_a1_oracle": d1, "delta_ak_oracle": dk}

        eta, kappa = self._fit_safe_fusion(prompts, responses, oof_logits, prior_beta, self.ref_name)
        self.eta, self.kappa = eta, kappa

        if cfg.enable_repair and cfg.mode == "full":
            self._fit_repair(
                prompts, responses, oof_logits, prior_beta, self.ref_name, oracle["y_rep"], oracle["e_alt"]
            )
        else:
            self.repair_enabled = False

        self._finalize_experts(prompts, responses, shuffle_seed)
        metrics = {
            "early_stop": 0.0,
            "delta_a1_oracle": d1,
            "delta_ak_oracle": dk,
            "kappa": float(self.kappa),
            "repair_enabled": float(self.repair_enabled),
            "gate_tau": float(self.gate_tau),
            "repairable_frac": float(oracle["repairable_frac"]),
        }
        if callback:
            callback(step + 1, metrics, cfg.oof_folds, 0)
        return metrics

    def _finalize_experts(self, prompts, responses, shuffle_seed: int) -> None:
        n = len(prompts)
        order = list(range(n))
        random.Random(shuffle_seed + 7).shuffle(order)
        n_temp = max(1, int(0.1 * n))
        temp_idx = order[:n_temp]
        fit_idx = order[n_temp:] or order
        for spec in self.expert_specs:
            state = self._train_expert(
                spec, prompts, responses, indices=fit_idx, shuffle_seed=shuffle_seed + 333
            )
            self._load(state)
            self.betas[spec.name] = self._fit_beta(prompts, responses, temp_idx)
            self.expert_states[spec.name] = state
        self._load(self.expert_states[self.ref_name])

    def _compute_oracle(self, prompts, responses, oof_logits, betas) -> dict[str, Any]:
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        a1 = {n: [] for n in names}
        ak = {n: [] for n in names}
        lc = {n: [] for n in names}
        for start in range(0, len(prompts), cfg.batch_size):
            idx = list(range(start, min(len(prompts), start + cfg.batch_size)))
            teacher = collate_responses([responses[i] for i in idx], torch.device("cpu"))
            for name in names:
                logits = torch.stack([oof_logits[name][i] for i in idx], dim=0)
                beta = float(betas.get(name, 1.0))
                scaled = logits * beta
                aa, kk = agreement_from_logits(scaled, teacher, k=cfg.exposure_k)
                a1[name].extend(aa.tolist())
                ak[name].extend(kk.tolist())
                lc[name].append(
                    float(
                        cal_loss(
                            scaled.to(self.backend.device),
                            _move_teacher(teacher, self.backend.device),
                            mode=cfg.api_mode,
                            beta=1.0,
                        ).cpu()
                    )
                )
        mean_a1 = {n: sum(a1[n]) / max(len(a1[n]), 1) for n in names}
        mean_ak = {n: sum(ak[n]) / max(len(ak[n]), 1) for n in names}
        mean_lc = {n: sum(lc[n]) / max(len(lc[n]), 1) for n in names}

        def key(n):
            return (mean_a1[n], mean_ak[n], -mean_lc[n])

        # R must be the strongest *pairwise* expert (design §2/§5), not listwise/plain.
        pair_like = [s.name for s in self.expert_specs if s.objective == "pairwise"]
        ref = max(pair_like or names, key=key)
        e_star, e_alt, y_rep = [], [], []
        for i in range(len(prompts)):
            def row_key(n, i=i):
                return (
                    a1[n][i],
                    ak[n][i],
                    -_row_cal(oof_logits[n][i], responses[i], betas.get(n, 1.0), cfg.api_mode),
                )

            star = max(names, key=row_key)
            e_star.append(star)
            alts = [n for n in names if n != ref]
            alt = max(alts, key=row_key) if alts else ref
            e_alt.append(alt)
            y_rep.append(1 if (a1[alt][i], ak[alt][i]) > (a1[ref][i], ak[ref][i]) else 0)
        oracle_a1 = sum(a1[e_star[i]][i] for i in range(len(prompts))) / max(len(prompts), 1)
        oracle_ak = sum(ak[e_star[i]][i] for i in range(len(prompts))) / max(len(prompts), 1)
        return {
            "ref_name": ref,
            "mean_a1": mean_a1,
            "mean_ak": mean_ak,
            "mean_lc": mean_lc,
            "oracle_a1": oracle_a1,
            "oracle_ak": oracle_ak,
            "delta_a1_oracle": oracle_a1 - mean_a1[ref],
            "delta_ak_oracle": oracle_ak - mean_ak[ref],
            "repairable_frac": sum(y_rep) / max(len(y_rep), 1),
            "y_rep": y_rep,
            "e_alt": e_alt,
            "e_star": e_star,
        }

    def _fit_safe_fusion(self, prompts, responses, oof_logits, betas, ref_name):
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        others = [n for n in names if n != ref_name]
        eta = {n: 1.0 / max(len(others), 1) for n in others}
        for _ in range(40):
            base = self._eta_cal_loss(prompts, responses, oof_logits, betas, eta, others)
            grads = {}
            for n in others:
                trial = dict(eta)
                trial[n] = eta[n] + 0.05
                s = sum(trial.values())
                trial = {k: v / s for k, v in trial.items()}
                grads[n] = self._eta_cal_loss(prompts, responses, oof_logits, betas, trial, others) - base
            for n in others:
                eta[n] = max(1e-6, eta[n] - 0.2 * grads[n])
            s = sum(eta.values())
            eta = {k: v / s for k, v in eta.items()}
            uni = 1.0 / len(others)
            eta = {k: (1 - cfg.eta_l2) * v + cfg.eta_l2 * uni for k, v in eta.items()}
            s = sum(eta.values())
            eta = {k: v / s for k, v in eta.items()}

        best_kappa, best_loss = 0.0, float("inf")
        a1_r, ak_r = self._mean_agreement(prompts, responses, oof_logits, betas, ref_name)
        for kappa in cfg.kappa_grid:
            a1, ak, loss = self._eval_safe_kappa(
                prompts, responses, oof_logits, betas, ref_name, eta, others, kappa
            )
            if a1 + 1e-12 >= a1_r and ak + 1e-12 >= ak_r and loss < best_loss:
                best_loss, best_kappa = loss, float(kappa)
        return eta, best_kappa

    def _eta_cal_loss(self, prompts, responses, oof_logits, betas, eta, others):
        cfg = self.config
        total, n = 0.0, 0
        for start in range(0, len(prompts), cfg.batch_size):
            idx = list(range(start, min(len(prompts), start + cfg.batch_size)))
            teacher = collate_responses([responses[i] for i in idx], self.backend.device)
            q = None
            for name in others:
                logits = torch.stack([oof_logits[name][i] for i in idx], dim=0).to(self.backend.device)
                p = F.softmax(logits * float(betas.get(name, 1.0)), dim=-1)
                q = eta[name] * p if q is None else q + eta[name] * p
            total += float(cal_loss_from_probs(q, teacher, mode=cfg.api_mode).cpu())
            n += 1
        return total / max(n, 1)

    def _mean_agreement(self, prompts, responses, oof_logits, betas, name):
        cfg = self.config
        a1s, aks = [], []
        for start in range(0, len(prompts), cfg.batch_size):
            idx = list(range(start, min(len(prompts), start + cfg.batch_size)))
            teacher = collate_responses([responses[i] for i in idx], torch.device("cpu"))
            logits = torch.stack([oof_logits[name][i] for i in idx], dim=0) * float(betas.get(name, 1.0))
            a1, ak = agreement_from_logits(logits, teacher, k=cfg.exposure_k)
            a1s.extend(a1.tolist())
            aks.extend(ak.tolist())
        return sum(a1s) / max(len(a1s), 1), sum(aks) / max(len(aks), 1)

    def _eval_safe_kappa(self, prompts, responses, oof_logits, betas, ref_name, eta, others, kappa):
        cfg = self.config
        a1s, aks, losses = [], [], []
        for start in range(0, len(prompts), cfg.batch_size):
            idx = list(range(start, min(len(prompts), start + cfg.batch_size)))
            teacher_cpu = collate_responses([responses[i] for i in idx], torch.device("cpu"))
            teacher = _move_teacher(teacher_cpu, self.backend.device)
            p_r = F.softmax(
                torch.stack([oof_logits[ref_name][i] for i in idx], dim=0).to(self.backend.device)
                * float(betas.get(ref_name, 1.0)),
                dim=-1,
            )
            q = None
            for name in others:
                p = F.softmax(
                    torch.stack([oof_logits[name][i] for i in idx], dim=0).to(self.backend.device)
                    * float(betas.get(name, 1.0)),
                    dim=-1,
                )
                q = eta[name] * p if q is None else q + eta[name] * p
            rho = safe_rho(p_r, q, k=cfg.exposure_k, gamma_safe=cfg.gamma_safe) * float(kappa)
            fused = mix_probs(p_r, q, rho)
            a1, ak = agreement_from_logits(fused.clamp_min(1e-8).log(), teacher, k=cfg.exposure_k)
            a1s.extend(a1.tolist())
            aks.extend(ak.tolist())
            losses.append(float(cal_loss_from_probs(fused, teacher, mode=cfg.api_mode).cpu()))
        return sum(a1s) / max(len(a1s), 1), sum(aks) / max(len(aks), 1), sum(losses) / max(len(losses), 1)

    def _fit_repair(self, prompts, responses, oof_logits, betas, ref_name, y_rep, e_alt):
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ref_index = names.index(ref_name)
        feats = []
        consensus = []
        for start in range(0, len(prompts), cfg.batch_size):
            idx = list(range(start, min(len(prompts), start + cfg.batch_size)))
            logits_list = [torch.stack([oof_logits[n][i] for i in idx], dim=0) for n in names]
            beta_list = [float(betas.get(n, 1.0)) for n in names]
            feats.append(
                gate_features_from_experts(
                    logits_list, ref_index=ref_index, k=cfg.exposure_k, betas=beta_list
                ).cpu()
            )
            if cfg.gate_require_consensus:
                consensus.append(
                    alt_challenger_consensus(
                        logits_list,
                        ref_index=ref_index,
                        betas=beta_list,
                        min_agree=int(cfg.gate_min_alt_agree),
                    ).cpu()
                )
        X = torch.cat(feats, dim=0)
        cons = (
            torch.cat(consensus, dim=0)
            if consensus
            else torch.ones(X.shape[0], dtype=torch.bool)
        )
        mu, std = X.mean(0), X.std(0).clamp_min(1e-6)
        Xn = (X - mu) / std
        y = torch.tensor(y_rep, dtype=torch.float32)
        n_pos = int(y.sum())
        self.diagnostics["gate_n_pos"] = n_pos
        self.diagnostics["gate_n"] = int(y.numel())
        self.diagnostics["gate_consensus_frac"] = float(cons.float().mean())
        if n_pos < max(5, int(cfg.gate_min_coverage * len(y))):
            self.repair_enabled = False
            self.diagnostics["repair_skip"] = "too_few_positives"
            return

        # Nested holdout for τ selection (avoid fitting threshold on train scores).
        order = list(range(len(y)))
        random.Random(17).shuffle(order)
        n_val = max(1, int(cfg.gate_val_fraction * len(order)))
        val_idx = order[:n_val]
        tr_idx = order[n_val:] or order
        X_tr, y_tr = Xn[tr_idx], y[tr_idx]
        X_val, y_val = Xn[val_idx], y[val_idx]
        cons_val = cons[val_idx]
        if int(y_tr.sum()) < 3 or int(y_val.sum()) < 1:
            X_tr, y_tr, X_val, y_val = Xn, y, Xn, y
            cons_val = cons

        w, b = fit_l1_logistic(X_tr, y_tr, l1=cfg.gate_l1)
        scores_val = predict_logistic(X_val, w, b)

        targets = list(getattr(cfg, "gate_precision_targets", None) or [float(cfg.gate_precision_lcb)])
        emp_floor = float(getattr(cfg, "gate_min_empirical_precision", targets[0]))
        curve = []
        best_tau = None
        best_pi = None
        for pi0 in targets:
            found = False
            for tau in torch.linspace(0.99, 0.05, 40).tolist():
                pred = (scores_val >= tau) & cons_val
                cov = float(pred.float().mean())
                pp = int(pred.sum())
                tp = int(((pred) & (y_val > 0.5)).sum())
                fp = int(((pred) & (y_val <= 0.5)).sum())
                lcb = wilson_lcb(tp, pp) if pp > 0 else 0.0
                prec = (tp / pp) if pp > 0 else 0.0
                curve.append(
                    {
                        "pi0": pi0,
                        "tau": tau,
                        "coverage": cov,
                        "precision": prec,
                        "lcb": lcb,
                        "pp": pp,
                        "tp": tp,
                        "fp": fp,
                    }
                )
                if (
                    (not found)
                    and cov >= cfg.gate_min_coverage
                    and lcb >= pi0
                    and prec + 1e-12 >= emp_floor
                ):
                    best_tau, best_pi = float(tau), float(pi0)
                    found = True
            if best_tau is not None:
                break

        feasible = [c for c in curve if c["coverage"] >= cfg.gate_min_coverage]
        self.diagnostics["gate_curve_best"] = max(feasible, key=lambda c: c["lcb"], default=None)
        self.diagnostics["gate_curve_at_min_cov"] = []
        for pi in targets:
            subset = [c for c in curve if abs(c["pi0"] - pi) < 1e-9 and c["coverage"] >= cfg.gate_min_coverage]
            self.diagnostics["gate_curve_at_min_cov"].append(
                max(subset, key=lambda c: c["lcb"], default={"pi0": pi, "lcb": 0.0, "coverage": 0.0, "precision": 0.0})
            )

        if best_tau is None:
            self.repair_enabled = False
            self.diagnostics["repair_skip"] = "no_tau_meets_precision"
            best = self.diagnostics.get("gate_curve_best") or {}
            self.diagnostics["gate_fail_detail"] = {
                "best_lcb_at_min_cov": best.get("lcb"),
                "best_precision": best.get("precision"),
                "best_coverage": best.get("coverage"),
                "best_fp": best.get("fp"),
                "targets": targets,
                "emp_floor": emp_floor,
                "min_coverage": cfg.gate_min_coverage,
                "consensus_frac": float(cons.float().mean()),
            }
            return

        # Refit gate on all OOF rows after τ chosen on holdout.
        w, b = fit_l1_logistic(Xn, y, l1=cfg.gate_l1)
        self.gate_w, self.gate_b, self.gate_tau = w, b, best_tau
        self.gate_mu, self.gate_std = mu.tolist(), std.tolist()
        self.repair_enabled = True
        self.diagnostics["gate_pi0_used"] = best_pi
        self.diagnostics["gate_tau"] = best_tau
        self.diagnostics["gate_require_consensus"] = bool(cfg.gate_require_consensus)
        self.diagnostics["gate_min_alt_agree"] = int(cfg.gate_min_alt_agree)

        alt_names = [n for n in names if n != ref_name]
        counts = {n: 0 for n in alt_names}
        for i, flag in enumerate(y_rep):
            if flag:
                counts[e_alt[i]] = counts.get(e_alt[i], 0) + 1
        self.diagnostics["repair_alt_counts"] = counts
        keep = [n for n in alt_names if counts.get(n, 0) >= cfg.min_expert_repair_support]
        if not keep:
            keep = [n for n in alt_names if counts.get(n, 0) >= 1]
        if not keep:
            self.repair_enabled = False
            self.diagnostics["repair_skip"] = "no_alt_experts"
            return
        self.selector_names = keep
        name_to_c = {n: i for i, n in enumerate(keep)}
        Xs, ys = [], []
        for i in range(len(prompts)):
            if y_rep[i] and e_alt[i] in name_to_c:
                Xs.append(Xn[i])
                ys.append(name_to_c[e_alt[i]])
        if len(Xs) < 5:
            self.repair_enabled = False
            self.diagnostics["repair_skip"] = "selector_too_few"
            return
        W, bias = fit_l1_multinomial(torch.stack(Xs), torch.tensor(ys), len(keep), l1=cfg.selector_l1)
        self.selector_W, self.selector_b = W, bias
        self.alpha_star = {}
        for e_name in keep:
            rows = [i for i in range(len(prompts)) if y_rep[i] and e_alt[i] == e_name]
            if not rows:
                self.alpha_star[e_name] = 1.0
                continue
            best = (-1.0, -1.0, float("inf"), 1.0)
            for alpha in cfg.repair_alpha_grid:
                a1, ak, lc = self._eval_repair_alpha(
                    prompts, responses, oof_logits, betas, ref_name, e_name, rows, alpha
                )
                if (a1, ak, -lc) > (best[0], best[1], -best[2]):
                    best = (a1, ak, lc, alpha)
            self.alpha_star[e_name] = float(best[3])

    def _eval_repair_alpha(self, prompts, responses, oof_logits, betas, ref_name, e_name, rows, alpha):
        cfg = self.config
        a1s, aks, lcs = [], [], []
        for start in range(0, len(rows), cfg.batch_size):
            idx = rows[start : start + cfg.batch_size]
            teacher = collate_responses([responses[i] for i in idx], self.backend.device)
            p_r = F.softmax(
                torch.stack([oof_logits[ref_name][i] for i in idx], dim=0).to(self.backend.device)
                * float(betas.get(ref_name, 1.0)),
                dim=-1,
            )
            p_e = F.softmax(
                torch.stack([oof_logits[e_name][i] for i in idx], dim=0).to(self.backend.device)
                * float(betas.get(e_name, 1.0)),
                dim=-1,
            )
            fused = mix_probs(p_r, p_e, alpha)
            a1, ak = agreement_from_logits(fused.clamp_min(1e-8).log(), teacher, k=cfg.exposure_k)
            a1s.extend(a1.tolist())
            aks.extend(ak.tolist())
            lcs.append(float(cal_loss_from_probs(fused, teacher, mode=cfg.api_mode).cpu()))
        return sum(a1s) / max(len(a1s), 1), sum(aks) / max(len(aks), 1), sum(lcs) / max(len(lcs), 1)

    def export_artifact(self) -> dict[str, Any]:
        return {
            "ref_name": self.ref_name,
            "betas": self.betas,
            "eta": self.eta,
            "kappa": self.kappa,
            "gamma_safe": self.config.gamma_safe,
            "exposure_k": self.config.exposure_k,
            "api_mode": self.config.api_mode,
            "mode": self.config.mode,
            "stopped_early": self.stopped_early,
            "repair_enabled": self.repair_enabled,
            "gate_w": None if self.gate_w is None else self.gate_w.cpu(),
            "gate_b": None if self.gate_b is None else self.gate_b.cpu(),
            "gate_tau": self.gate_tau,
            "gate_mu": self.gate_mu,
            "gate_std": self.gate_std,
            "gate_require_consensus": bool(self.config.gate_require_consensus),
            "gate_min_alt_agree": int(self.config.gate_min_alt_agree),
            "selector_names": self.selector_names,
            "selector_W": None if self.selector_W is None else self.selector_W.cpu(),
            "selector_b": None if self.selector_b is None else self.selector_b.cpu(),
            "selector_confidence": self.config.selector_confidence,
            "alpha_star": self.alpha_star,
            "expert_names": [s.name for s in self.expert_specs],
            "expert_states": {
                name: {k: v.cpu() for k, v in state.items()}
                for name, state in self.expert_states.items()
            },
            "diagnostics": {
                k: v for k, v in self.diagnostics.items() if k not in {"y_rep", "e_alt", "e_star"}
            },
        }

    def state_dict(self) -> dict[str, Any]:
        return {"artifact": self.export_artifact(), "diagnostics": self.diagnostics}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        art = state.get("artifact", state)
        self.ref_name = art["ref_name"]
        self.betas = art.get("betas", {})
        self.eta = art.get("eta", {})
        self.kappa = float(art.get("kappa", 0.0))
        self.stopped_early = bool(art.get("stopped_early", False))
        self.repair_enabled = bool(art.get("repair_enabled", False))
        self.gate_w = art.get("gate_w")
        self.gate_b = art.get("gate_b")
        self.gate_tau = float(art.get("gate_tau", 1.0))
        self.gate_mu = art.get("gate_mu")
        self.gate_std = art.get("gate_std")
        self.selector_names = list(art.get("selector_names", []))
        self.selector_W = art.get("selector_W")
        self.selector_b = art.get("selector_b")
        self.alpha_star = dict(art.get("alpha_star", {}))
        self.expert_states = {
            name: {k: v.clone() for k, v in st.items()}
            for name, st in art.get("expert_states", {}).items()
        }
        self.diagnostics = state.get("diagnostics", art.get("diagnostics", {}))
        if self.ref_name in self.expert_states:
            self._load(self.expert_states[self.ref_name])
