"""SPWR-PF-TK v2: token-level set repair + structured projection (no expert takeover)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.oracle.types import OracleResponse

from .common import TeacherBatch, collate_responses
from .spwr_pf import ExpertSpec, SPWRPFConfig, SPWRPFTrainer, _move_teacher
from .spwr_pf_losses import (
    agreement_from_logits,
    cal_loss,
    cal_loss_from_probs,
    fit_l1_logistic,
    fit_l1_multinomial,
    mix_probs,
    predict_logistic,
    predict_multinomial,
    safe_rho,
    wilson_lcb,
)
from .spwr_pf_tk_losses import (
    candidate_union,
    fit_positive_temperature,
    project_distribution,
    select_best_swap,
    swap_pair_features,
    token_membership_features,
    topk_ids,
    winner_features,
)


@dataclass
class SPWRPFTKConfig(SPWRPFConfig):
    """Extends PF expert-bank/safe-fusion config with token-level TK stages."""

    candidate_m: int = 32
    projection_support: int = 48
    j_max: int = 1
    swap_precision_lcb: float = 0.80
    # Empirical precision floor used by gate_rule=lift (and as Wilson fallback).
    swap_precision_emp: float = 0.62
    swap_min_labeled: int = 6
    swap_min_coverage: float = 0.008
    # Never remove tokens among R's top-`swap_protect_ranks` (protect Top-1/3/5).
    swap_protect_ranks: int = 5
    pi_insert_min: float = 0.45
    pi_remove_max: float = 0.55
    lambda_h: float = 2.5
    lambda_b_grid: list[float] = field(default_factory=lambda: [0.0, 0.05, 0.1, 0.2])
    tau_plus_grid: list[float] = field(default_factory=lambda: [0.45, 0.55, 0.65, 0.75, 0.85])
    tau_minus_grid: list[float] = field(default_factory=lambda: [0.50, 0.40, 0.30, 0.20, 0.10])
    delta_swap: float = 0.0
    winner_in_lcb: float = 0.80
    winner_precision_emp: float = 0.62
    winner_cross_lcb: float = 0.90  # minimum confidence for cross-set winner inserts
    winner_cross_margin: float = 0.15  # τ_cross ≥ τ_in + margin (then max with winner_cross_lcb)
    # Soft membership floor for cross inserts at eval (artifact field).
    winner_cross_pi_min: float = 0.55
    # Soft-threshold cross: w=σ(α(conf-τ)); hard insert if w≥0.5 else soft logit boost.
    winner_cross_soft: bool = False
    winner_cross_alpha: float = 12.0
    winner_cross_soft_floor: float = 0.20
    winner_min_coverage: float = 0.02
    winner_min_labeled: int = 6
    hard_neg_ratio: float = 2.0
    eps1: float = 1e-4
    epsk: float = 1e-4
    tau_fast: float = 0.02
    eps_proj: float = 0.05
    dykstra_sweeps: int = 16
    union_lift_min: float = 0.005  # stop condition A
    oracle_swap_lift_min: float = 0.005
    gate_val_fraction: float = 0.25
    score_fraction: float = 0.15
    mode: str = "full"  # full | safe_only | diag
    enable_swap: bool = True
    enable_winner: bool = True
    enable_projection: bool = True
    # Prefer κ maximizing Top-k among safe options (then Top-1, then cal).
    kappa_prefer_topk: bool = True
    # If true, skip fusion entirely (κ=0): ranking stays on the pairwise ref expert.
    force_kappa_zero: bool = False
    # wilson: strict Wilson LCB; lift: maximize ΔTop-k under empirical precision + ΔT1/3≥0.
    # lift_any: open swap on any non-negative Top-10 lift with weak precision.
    gate_rule: str = "wilson"  # wilson | lift | lift_any
    # Allow tiny mean Top-3 drop when unlocking swap (Top-1 still hard-protected).
    swap_tol_top3: float = 0.0
    # If classifier gate fails, open swap via membership π-margin greedy search.
    enable_pi_greedy_swap: bool = True
    pi_margin_min: float = 0.05
    # Emit Top-k by ref order with forced winner (avoids projection destroying Top-10).
    preserve_ref_order: bool = False
    # Allow cross-set winner promotion without a prior swap when confidence is high.
    winner_allow_cross: bool = False
    # When selecting ref among pairwise experts, prefer Top-1 then Top-k.
    ref_prefer_top1: bool = False
    # If set (e.g. "midpair"), lock the ranking scaffold to that pairwise expert.
    force_ref_name: str | None = None
    # Winner τ selection: gate (precision-first) | lift_first (ΔTop-1 then coverage) | fixed.
    winner_select: str = "gate"
    winner_tau_max: float = 0.95
    winner_tau_min: float = 0.45
    # Skip temperature recalibration (score_beta≡1).
    force_score_beta_one: bool = False
    # disable legacy PF expert-takeover gate
    enable_repair: bool = False


class SPWRPFTKTrainer(SPWRPFTrainer):
    """Pareto bank + safe fusion + token swap/winner + structured projection."""

    def __init__(self, backend: LanguageModelBackend, config: SPWRPFTKConfig):
        super().__init__(backend, config)
        self.config: SPWRPFTKConfig = config
        self.mem_w: torch.Tensor | None = None
        self.mem_b: torch.Tensor | None = None
        self.mem_mu: list[float] | None = None
        self.mem_std: list[float] | None = None
        self.swap_W: torch.Tensor | None = None
        self.swap_b: torch.Tensor | None = None
        self.swap_mu: list[float] | None = None
        self.swap_std: list[float] | None = None
        self.lambda_b: float = 0.0
        self.tau_plus: float = 1.0
        self.tau_minus: float = 0.0
        self.swap_enabled: bool = False
        self.swap_mode: str = "off"
        self.pi_margin_min: float = float(getattr(config, "pi_margin_min", 0.05))
        self.win_w: torch.Tensor | None = None
        self.win_b: torch.Tensor | None = None
        self.win_mu: list[float] | None = None
        self.win_std: list[float] | None = None
        self.tau_win_in: float = 1.0
        self.tau_win_cross: float = 1.0
        self.winner_enabled: bool = False
        self.score_beta: float = 1.0
        self.swap_protect_ranks: int = int(config.swap_protect_ranks)
        self.pi_insert_min: float = float(config.pi_insert_min)
        self.pi_remove_max: float = float(config.pi_remove_max)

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
        # R = strongest pairwise Top-10 (OOF)
        oracle = self._compute_ref_topk(prompts, responses, oof_logits, prior_beta)
        self.diagnostics.update(oracle)
        self.ref_name = oracle["ref_name"]

        eta, kappa = self._fit_safe_fusion(prompts, responses, oof_logits, prior_beta, self.ref_name)
        if bool(getattr(cfg, "force_kappa_zero", False)):
            kappa = 0.0
            self.diagnostics["kappa_forced_zero"] = True
        self.eta, self.kappa = eta, kappa

        # Nested splits for gate / score
        order = list(range(n))
        random.Random(shuffle_seed + 5).shuffle(order)
        n_score = max(1, int(cfg.score_fraction * n))
        n_val = max(1, int(cfg.gate_val_fraction * (n - n_score)))
        score_idx = order[:n_score]
        rest = order[n_score:]
        val_idx = rest[:n_val]
        gate_idx = rest[n_val:] or rest

        diag = self._diagnose_union_oracle(prompts, responses, oof_logits, prior_beta, self.ref_name)
        self.diagnostics.update(diag)

        self.swap_enabled = False
        self.winner_enabled = False
        if cfg.mode == "full" and (cfg.enable_swap or cfg.enable_winner):
            # Membership is required by winner features even when swap is disabled.
            self._fit_membership(prompts, responses, oof_logits, prior_beta, self.ref_name, gate_idx)
        if cfg.mode == "full" and cfg.enable_swap and self.mem_w is not None and not diag.get("stop_swap", False):
            self._fit_membership_and_swap(
                prompts, responses, oof_logits, prior_beta, self.ref_name, gate_idx, val_idx
            )
        if cfg.mode == "full" and cfg.enable_winner and self.mem_w is not None:
            self._fit_winner(prompts, responses, oof_logits, prior_beta, self.ref_name, gate_idx, val_idx)

        if bool(getattr(cfg, "force_score_beta_one", False)):
            self.score_beta = 1.0
            self.diagnostics["score_beta_forced_one"] = True
        else:
            self.score_beta = self._fit_score_beta(prompts, responses, oof_logits, prior_beta, score_idx)
        self._finalize_experts(prompts, responses, shuffle_seed)
        # Keep score_beta as final rank-preserving calibration on top of expert betas.

        metrics = {
            "early_stop": 0.0,
            "kappa": float(self.kappa),
            "swap_enabled": float(self.swap_enabled),
            "winner_enabled": float(self.winner_enabled),
            "score_beta": float(self.score_beta),
            "union_lift": float(diag.get("union_lift", 0.0)),
            "oracle_swap_lift": float(diag.get("oracle_swap_lift", 0.0)),
        }
        if callback:
            callback(step + 1, metrics, cfg.oof_folds, 0)
        return metrics

    def _compute_ref_topk(self, prompts, responses, oof_logits, betas) -> dict[str, Any]:
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ak = {n: [] for n in names}
        a1 = {n: [] for n in names}
        for start in range(0, len(prompts), cfg.batch_size):
            idx = list(range(start, min(len(prompts), start + cfg.batch_size)))
            teacher = collate_responses([responses[i] for i in idx], torch.device("cpu"))
            for name in names:
                logits = torch.stack([oof_logits[name][i] for i in idx], dim=0) * float(betas.get(name, 1.0))
                aa, kk = agreement_from_logits(logits, teacher, k=cfg.exposure_k)
                a1[name].extend(aa.tolist())
                ak[name].extend(kk.tolist())
        pair_like = [s.name for s in self.expert_specs if s.objective == "pairwise"]
        mean_ak = {n: sum(ak[n]) / max(len(ak[n]), 1) for n in names}
        mean_a1 = {n: sum(a1[n]) / max(len(a1[n]), 1) for n in names}

        def key(n):
            if bool(getattr(cfg, "ref_prefer_top1", False)):
                return (mean_a1[n], mean_ak[n])
            return (mean_ak[n], mean_a1[n])

        forced = getattr(cfg, "force_ref_name", None)
        if forced and forced in names:
            ref = str(forced)
            self.diagnostics["ref_forced"] = ref
        else:
            ref = max(pair_like or names, key=key)
        return {"ref_name": ref, "mean_ak": mean_ak, "mean_a1": mean_a1, "topk_R": mean_ak[ref]}

    def _diagnose_union_oracle(self, prompts, responses, oof_logits, betas, ref_name) -> dict[str, Any]:
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ref_i = names.index(ref_name)
        unions, oracles, top_r = [], [], []
        for i in range(len(prompts)):
            teacher = collate_responses([responses[i]], torch.device("cpu"))
            victim = set(int(t) for t in teacher.token_ids[0, teacher.mask[0]].tolist())
            kx = max(len(victim), 1)
            zs = [oof_logits[n][i] * float(betas.get(n, 1.0)) for n in names]
            s_r = set(topk_ids(zs[ref_i].unsqueeze(0), cfg.exposure_k)[0].tolist())
            u = set(s_r)
            for z in zs:
                u |= set(topk_ids(z.unsqueeze(0), cfg.candidate_m)[0].tolist())
            unions.append(len(u & victim) / float(kx))
            top_r.append(len(s_r & victim) / float(kx))
            # conservative swap oracle J_max=1
            best = len(s_r & victim)
            for j in u - s_r:
                for c in s_r - {int(teacher.winner_ids[0].item())}:
                    s2 = (s_r - {c}) | {j}
                    best = max(best, len(s2 & victim))
            oracles.append(best / float(kx))
        union_mean = sum(unions) / max(len(unions), 1)
        top_r_mean = sum(top_r) / max(len(top_r), 1)
        oracle_mean = sum(oracles) / max(len(oracles), 1)
        union_lift = union_mean - top_r_mean
        oracle_lift = oracle_mean - top_r_mean
        stop = union_lift < cfg.union_lift_min and oracle_lift < cfg.oracle_swap_lift_min
        return {
            "union_recall": union_mean,
            "topk_R_mean": top_r_mean,
            "union_lift": union_lift,
            "oracle_swap_overlap": oracle_mean,
            "oracle_swap_lift": oracle_lift,
            "stop_swap": stop,
            "stop_reason": "no_candidate_complementarity" if stop else None,
        }

    def _row_experts(self, oof_logits, betas, names, i):
        return [oof_logits[n][i] * float(betas.get(n, 1.0)) for n in names]

    def _fit_safe_fusion(self, prompts, responses, oof_logits, betas, ref_name):
        """Like parent, but optionally pick κ by Top-k then Top-1 then cal loss."""
        eta, kappa = super()._fit_safe_fusion(prompts, responses, oof_logits, betas, ref_name)
        cfg = self.config
        if not getattr(cfg, "kappa_prefer_topk", True):
            return eta, kappa
        names = [s.name for s in self.expert_specs]
        others = [n for n in names if n != ref_name]
        a1_r, ak_r = self._mean_agreement(prompts, responses, oof_logits, betas, ref_name)
        best = None
        for k in cfg.kappa_grid:
            a1, ak, loss = self._eval_safe_kappa(
                prompts, responses, oof_logits, betas, ref_name, eta, others, k
            )
            if a1 + 1e-12 < a1_r or ak + 1e-12 < ak_r:
                continue
            key = (ak, a1, -loss, -abs(float(k)))
            if best is None or key > best[0]:
                best = (key, float(k))
        if best is not None:
            kappa = best[1]
        return eta, kappa

    @staticmethod
    def _set_overlap(proxy_ordered: list[int], victim: set[int], k: int) -> float:
        left = [t for t in proxy_ordered[:k]]
        if not left:
            return 0.0
        return len(set(left) & victim) / float(len(left))

    def _fit_membership(self, prompts, responses, oof_logits, betas, ref_name, gate_idx) -> bool:
        """Fit token-membership logistic used by swap/winner features."""
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ref_i = names.index(ref_name)
        X_mem, y_mem = [], []
        for i in gate_idx:
            teacher = collate_responses([responses[i]], torch.device("cpu"))
            victim = set(int(t) for t in teacher.token_ids[0, teacher.mask[0]].tolist())
            zs = self._row_experts(oof_logits, betas, names, i)
            s_r = set(topk_ids(zs[ref_i].unsqueeze(0), cfg.exposure_k)[0].tolist())
            u = set(s_r)
            for z in zs:
                u |= set(topk_ids(z.unsqueeze(0), cfg.candidate_m)[0].tolist())
            pos = sorted(u & victim)
            hard_neg = []
            for c in sorted(u - victim):
                votes = sum(1 for z in zs if int((z > z[c]).sum()) + 1 <= cfg.exposure_k)
                if votes >= 1:
                    hard_neg.append(c)
            negs = hard_neg[:]
            other = [c for c in sorted(u - victim) if c not in negs]
            random.Random(i + 3).shuffle(other)
            need = max(len(pos), 1) * int(cfg.hard_neg_ratio)
            negs = (negs + other)[:need] or other[:need]
            toks = pos + negs
            if not toks:
                continue
            feats = token_membership_features(zs, ref_index=ref_i, token_ids=toks, k=cfg.exposure_k)
            labs = [1.0 if c in victim else 0.0 for c in toks]
            X_mem.append(feats)
            y_mem.extend(labs)
        if not X_mem or sum(y_mem) < 5:
            self.diagnostics["membership_skip"] = "too_few_membership_labels"
            return False
        Xm = torch.cat(X_mem, dim=0)
        ym = torch.tensor(y_mem, dtype=torch.float32)
        mu, std = Xm.mean(0), Xm.std(0).clamp_min(1e-6)
        Xn = (Xm - mu) / std
        self.mem_w, self.mem_b = fit_l1_logistic(Xn, ym, l1=cfg.gate_l1)
        self.mem_mu, self.mem_std = mu.tolist(), std.tolist()
        return True

    def _fit_membership_and_swap(self, prompts, responses, oof_logits, betas, ref_name, gate_idx, val_idx):
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ref_i = names.index(ref_name)
        if self.mem_w is None:
            if not self._fit_membership(prompts, responses, oof_logits, betas, ref_name, gate_idx):
                self.diagnostics["swap_skip"] = "too_few_membership_labels"
                return
        mu = torch.tensor(self.mem_mu)
        std = torch.tensor(self.mem_std).clamp_min(1e-6)

        # swap triples on gate_idx
        X_sw, y_sw = [], []
        for i in gate_idx:
            teacher = collate_responses([responses[i]], torch.device("cpu"))
            victim = set(int(t) for t in teacher.token_ids[0, teacher.mask[0]].tolist())
            winner = int(teacher.winner_ids[0].item())
            zs = self._row_experts(oof_logits, betas, names, i)
            s_r = list(topk_ids(zs[ref_i].unsqueeze(0), cfg.exposure_k)[0].tolist())
            s_set = set(s_r)
            u = set(s_set)
            for z in zs:
                u |= set(topk_ids(z.unsqueeze(0), cfg.candidate_m)[0].tolist())
            feats_map = {}
            toks = sorted(u)
            feat_mat = token_membership_features(zs, ref_index=ref_i, token_ids=toks, k=cfg.exposure_k)
            feat_n = (feat_mat - mu) / std
            pis = predict_logistic(feat_n, self.mem_w, self.mem_b)
            for t, f, p in zip(toks, feat_n, pis.tolist()):
                feats_map[t] = (f, p)
            inserts = sorted(u - s_set)
            removes = [c for c in s_r if c != winner]
            for j in inserts:
                for c in removes:
                    y = (1 if j in victim else 0) - (1 if c in victim else 0)  # -1/0/+1
                    chi = swap_pair_features(feats_map[j][0], feats_map[c][0], feats_map[j][1], feats_map[c][1])
                    X_sw.append(chi)
                    y_sw.append(y + 1)  # map to {0,1,2}
        if len(X_sw) < 20:
            self.diagnostics["swap_skip"] = "too_few_swap_pairs"
            return
        Xs = torch.stack(X_sw)
        ys = torch.tensor(y_sw, dtype=torch.long)
        smu, sstd = Xs.mean(0), Xs.std(0).clamp_min(1e-6)
        Xsn = (Xs - smu) / sstd
        self.swap_W, self.swap_b = fit_l1_multinomial(Xsn, ys, 3, l1=cfg.selector_l1)
        self.swap_mu, self.swap_std = smu.tolist(), sstd.tolist()

        # nested threshold + lambda_b on val: maximize Top-10/5 lift without hurting Top-1/3
        best = None
        for lb in cfg.lambda_b_grid:
            for tp in cfg.tau_plus_grid:
                for tm in cfg.tau_minus_grid:
                    tp_c = tn_c = 0
                    n_acc = 0
                    d1 = d3 = d5 = d10 = 0.0
                    for i in val_idx:
                        teacher = collate_responses([responses[i]], torch.device("cpu"))
                        victim = set(int(t) for t in teacher.token_ids[0, teacher.mask[0]].tolist())
                        winner = int(teacher.winner_ids[0].item())
                        zs = self._row_experts(oof_logits, betas, names, i)
                        s_r = list(topk_ids(zs[ref_i].unsqueeze(0), cfg.exposure_k)[0].tolist())
                        scores = F.softmax(zs[ref_i], dim=-1)
                        before = sorted(s_r, key=lambda t: float(scores[t]), reverse=True)
                        pick = self._predict_swap_for_row(
                            zs, ref_i, s_r, winner, mu, std, smu, sstd, tp, tm, lb
                        )
                        after = list(before)
                        if pick is not None:
                            j, c = pick
                            n_acc += 1
                            y = (1 if j in victim else 0) - (1 if c in victim else 0)
                            if y > 0:
                                tp_c += 1
                            elif y < 0:
                                tn_c += 1
                            after = [j if x == c else x for x in after]
                            if j not in after:
                                after.append(j)
                            after = sorted(set(after), key=lambda t: float(scores[t]) if t != j else float(scores[j]) + 1e-6, reverse=True)
                            after = after[: cfg.exposure_k]
                        d1 += self._set_overlap(after, victim, 1) - self._set_overlap(before, victim, 1)
                        d3 += self._set_overlap(after, victim, 3) - self._set_overlap(before, victim, 3)
                        d5 += self._set_overlap(after, victim, 5) - self._set_overlap(before, victim, 5)
                        d10 += self._set_overlap(after, victim, 10) - self._set_overlap(before, victim, 10)
                    n_val = max(len(val_idx), 1)
                    if n_acc < max(1, int(cfg.swap_min_coverage * n_val)):
                        continue
                    denom = tp_c + tn_c
                    if denom <= 0:
                        continue
                    prec = tp_c / float(denom)
                    lcb = wilson_lcb(tp_c, denom)
                    rule = str(getattr(cfg, "gate_rule", "wilson")).lower()
                    if rule in {"lift", "lift_any"}:
                        # Ranking-first: require net-beneficial swaps + empirical precision.
                        min_lab = int(getattr(cfg, "swap_min_labeled", 6))
                        if rule == "lift_any":
                            min_lab = min(min_lab, 3)
                        if denom < min_lab:
                            continue
                        prec_floor = float(getattr(cfg, "swap_precision_emp", 0.62))
                        if rule == "lift_any":
                            prec_floor = min(prec_floor, 0.50)
                        if prec < prec_floor or tp_c <= tn_c:
                            continue
                    else:
                        # Wilson primary; fall back to empirical if LCB is starved by small n.
                        wilson_ok = lcb >= cfg.swap_precision_lcb and tp_c > tn_c
                        emp_ok = (
                            denom >= int(getattr(cfg, "swap_min_labeled", 6))
                            and prec >= float(getattr(cfg, "swap_precision_emp", 0.62))
                            and tp_c > tn_c
                        )
                        if not (wilson_ok or emp_ok):
                            continue
                    d1 /= n_val
                    d3 /= n_val
                    d5 /= n_val
                    d10 /= n_val
                    # Hard: do not hurt Top-1; allow tiny Top-3 noise under swap_tol_top3.
                    tol3 = float(getattr(cfg, "swap_tol_top3", 0.0))
                    if d1 < -1e-9 or d3 < -tol3:
                        continue
                    # Prefer Top-10 lift, then Top-5, then precision evidence.
                    score = (d10, d5, d1, lcb, prec, n_acc)
                    if best is None or score > best[0]:
                        best = (score, lb, tp, tm, tp_c, tn_c, n_acc, d1, d3, d5, d10)
        if best is None:
            # Classifier gate starved: fall back to membership-margin (π) swaps.
            if bool(getattr(cfg, "enable_pi_greedy_swap", True)) and self.mem_w is not None:
                if self._fit_pi_greedy_swap(
                    prompts, responses, oof_logits, betas, ref_name, val_idx, mu, std
                ):
                    return
            self.diagnostics["swap_skip"] = "no_tau_meets_precision"
            self.diagnostics["swap_fail_detail"] = {
                "val_n": len(val_idx),
                "protect_ranks": cfg.swap_protect_ranks,
                "pi_insert_min": cfg.pi_insert_min,
                "pi_remove_max": cfg.pi_remove_max,
                "swap_precision_lcb": cfg.swap_precision_lcb,
                "swap_precision_emp": getattr(cfg, "swap_precision_emp", None),
                "gate_rule": getattr(cfg, "gate_rule", "wilson"),
            }
            return
        _, self.lambda_b, self.tau_plus, self.tau_minus, tp_c, tn_c, n_acc, d1, d3, d5, d10 = best
        self.swap_enabled = True
        self.swap_mode = "classifier"
        self.diagnostics["swap_mode"] = "classifier"
        self.diagnostics["swap_tau_plus"] = self.tau_plus
        self.diagnostics["swap_tau_minus"] = self.tau_minus
        self.diagnostics["swap_lambda_b"] = self.lambda_b
        self.diagnostics["swap_val_beneficial"] = tp_c
        self.diagnostics["swap_val_harmful"] = tn_c
        self.diagnostics["swap_val_accepted"] = n_acc
        self.diagnostics["swap_val_d_top1"] = d1
        self.diagnostics["swap_val_d_top3"] = d3
        self.diagnostics["swap_val_d_top5"] = d5
        self.diagnostics["swap_val_d_top10"] = d10
        self.diagnostics["swap_gate_rule"] = str(getattr(cfg, "gate_rule", "wilson"))

    def _fit_pi_greedy_swap(self, prompts, responses, oof_logits, betas, ref_name, val_idx, mu, std) -> bool:
        """Open swap via membership π margin when the 3-class selector cannot clear gates."""
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ref_i = names.index(ref_name)
        insert_grid = sorted(
            {
                float(cfg.pi_insert_min),
                max(0.20, float(cfg.pi_insert_min) - 0.08),
                max(0.15, float(cfg.pi_insert_min) - 0.15),
                0.25,
                0.30,
                0.35,
            }
        )
        remove_grid = sorted(
            {
                float(cfg.pi_remove_max),
                min(0.90, float(cfg.pi_remove_max) + 0.08),
                min(0.95, float(cfg.pi_remove_max) + 0.15),
                0.65,
                0.70,
                0.75,
            },
            reverse=True,
        )
        margin_grid = [0.02, 0.05, 0.08, 0.12, 0.18]
        tol3 = float(getattr(cfg, "swap_tol_top3", 0.005))
        best = None
        for pi_in in insert_grid:
            for pi_rm in remove_grid:
                if pi_in >= pi_rm:
                    continue
                for margin in margin_grid:
                    tp_c = tn_c = n_acc = 0
                    d1 = d3 = d5 = d10 = 0.0
                    for i in val_idx:
                        teacher = collate_responses([responses[i]], torch.device("cpu"))
                        victim = set(int(t) for t in teacher.token_ids[0, teacher.mask[0]].tolist())
                        winner = int(teacher.winner_ids[0].item())
                        zs = self._row_experts(oof_logits, betas, names, i)
                        s_r = list(topk_ids(zs[ref_i].unsqueeze(0), cfg.exposure_k)[0].tolist())
                        scores = F.softmax(zs[ref_i], dim=-1)
                        before = sorted(s_r, key=lambda t: float(scores[t]), reverse=True)
                        pick = self._predict_pi_greedy_swap(
                            zs, ref_i, s_r, winner, mu, std, pi_in, pi_rm, margin
                        )
                        after = list(before)
                        if pick is not None:
                            j, c = pick
                            n_acc += 1
                            y = (1 if j in victim else 0) - (1 if c in victim else 0)
                            if y > 0:
                                tp_c += 1
                            elif y < 0:
                                tn_c += 1
                            after = [j if x == c else x for x in after]
                            if j not in after:
                                after.append(j)
                            after = sorted(
                                set(after),
                                key=lambda t: float(scores[t]) if t != j else float(scores[j]) + 1e-6,
                                reverse=True,
                            )
                            after = after[: cfg.exposure_k]
                        d1 += self._set_overlap(after, victim, 1) - self._set_overlap(before, victim, 1)
                        d3 += self._set_overlap(after, victim, 3) - self._set_overlap(before, victim, 3)
                        d5 += self._set_overlap(after, victim, 5) - self._set_overlap(before, victim, 5)
                        d10 += self._set_overlap(after, victim, 10) - self._set_overlap(before, victim, 10)
                    n_val = max(len(val_idx), 1)
                    if n_acc < max(1, int(cfg.swap_min_coverage * n_val)):
                        continue
                    denom = tp_c + tn_c
                    if denom < int(getattr(cfg, "swap_min_labeled", 5)):
                        continue
                    prec = tp_c / float(denom)
                    if prec < float(getattr(cfg, "swap_precision_emp", 0.55)) or tp_c <= tn_c:
                        continue
                    d1 /= n_val
                    d3 /= n_val
                    d5 /= n_val
                    d10 /= n_val
                    if d1 < -1e-9 or d3 < -tol3:
                        continue
                    rule = str(getattr(cfg, "gate_rule", "lift")).lower()
                    if rule == "lift_any":
                        # Open on any non-negative Top-10 (or Top-5) lift.
                        if d10 < -1e-9 and d5 < -1e-9:
                            continue
                    else:
                        # Require non-negative Top-5/10 lift (the point of opening swap).
                        if d10 < -1e-9 and d5 < -1e-9:
                            continue
                        if d10 < -1e-9 and d5 < 1e-9:
                            continue
                    key = (d10, d5, d1, prec, n_acc, -margin)
                    if best is None or key > best[0]:
                        best = (key, pi_in, pi_rm, margin, tp_c, tn_c, n_acc, d1, d3, d5, d10)
        if best is None:
            self.diagnostics["swap_pi_greedy_skip"] = "no_pi_grid_meets_lift"
            return False
        _, pi_in, pi_rm, margin, tp_c, tn_c, n_acc, d1, d3, d5, d10 = best
        self.swap_enabled = True
        self.swap_mode = "pi_greedy"
        # Reuse τ slots as no-ops for classifier path; π thresholds are authoritative.
        self.tau_plus = 0.0
        self.tau_minus = 1.0
        self.lambda_b = 0.0
        self.config.pi_insert_min = float(pi_in)
        self.config.pi_remove_max = float(pi_rm)
        self.pi_margin_min = float(margin)
        self.diagnostics["swap_mode"] = "pi_greedy"
        self.diagnostics["swap_pi_insert"] = float(pi_in)
        self.diagnostics["swap_pi_remove"] = float(pi_rm)
        self.diagnostics["swap_pi_margin"] = float(margin)
        self.diagnostics["swap_val_beneficial"] = tp_c
        self.diagnostics["swap_val_harmful"] = tn_c
        self.diagnostics["swap_val_accepted"] = n_acc
        self.diagnostics["swap_val_d_top1"] = d1
        self.diagnostics["swap_val_d_top3"] = d3
        self.diagnostics["swap_val_d_top5"] = d5
        self.diagnostics["swap_val_d_top10"] = d10
        self.diagnostics.pop("swap_skip", None)
        return True

    def _predict_pi_greedy_swap(self, zs, ref_i, s_r, winner, mu, std, pi_in, pi_rm, margin):
        cfg = self.config
        s_set = set(s_r)
        u = set(s_set)
        for z in zs:
            u |= set(topk_ids(z.unsqueeze(0), cfg.candidate_m)[0].tolist())
        toks = sorted(u)
        feat_mat = token_membership_features(zs, ref_index=ref_i, token_ids=toks, k=cfg.exposure_k)
        feat_n = (feat_mat - mu) / std
        pis = predict_logistic(feat_n, self.mem_w, self.mem_b)
        feats_map = {t: float(p) for t, p in zip(toks, pis.tolist())}
        protect = max(0, int(cfg.swap_protect_ranks))
        removable = [x for idx, x in enumerate(s_r) if idx >= protect and x != winner]
        best = None
        best_score = -1e9
        for j in sorted(u - s_set):
            pi_j = feats_map.get(j, 0.0)
            if pi_j < float(pi_in):
                continue
            for c in removable:
                pi_c = feats_map.get(c, 1.0)
                if pi_c > float(pi_rm):
                    continue
                m = pi_j - pi_c
                if m < float(margin):
                    continue
                if m > best_score:
                    best_score = m
                    best = (j, c)
        return best

    def _predict_swap_for_row(self, zs, ref_i, s_r, winner, mu, std, smu, sstd, tp, tm, lb):
        cfg = self.config
        s_set = set(s_r)
        u = set(s_set)
        for z in zs:
            u |= set(topk_ids(z.unsqueeze(0), cfg.candidate_m)[0].tolist())
        toks = sorted(u)
        feat_mat = token_membership_features(zs, ref_index=ref_i, token_ids=toks, k=cfg.exposure_k)
        feat_n = (feat_mat - mu) / std
        pis = predict_logistic(feat_n, self.mem_w, self.mem_b)
        feats_map = {t: (f, p) for t, f, p in zip(toks, feat_n, pis.tolist())}
        p0 = F.softmax(zs[ref_i], dim=-1)
        protect = max(0, int(cfg.swap_protect_ranks))
        # Only remove from the unprotected tail of R's Top-k (keep Top-1/3/5 members).
        removable = [x for idx, x in enumerate(s_r) if idx >= protect and x != winner]
        cands = []
        for j in sorted(u - s_set):
            pi_j = feats_map[j][1]
            if pi_j < float(cfg.pi_insert_min):
                continue
            for c in removable:
                pi_c = feats_map[c][1]
                if pi_c > float(cfg.pi_remove_max):
                    continue
                chi = swap_pair_features(feats_map[j][0], feats_map[c][0], pi_j, pi_c)
                chi_n = (chi - smu) / sstd
                dist = predict_multinomial(chi_n.unsqueeze(0), self.swap_W, self.swap_b)[0]
                pp, pm = float(dist[2]), float(dist[0])
                cands.append((j, c, pp, pm, float(p0[j].log()), float(p0[c].log())))
        return select_best_swap(
            cands,
            tau_plus=tp,
            tau_minus=tm,
            delta_swap=cfg.delta_swap,
            lambda_h=cfg.lambda_h,
            lambda_b=lb,
        )

    def _fit_winner(self, prompts, responses, oof_logits, betas, ref_name, gate_idx, val_idx):
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ref_i = names.index(ref_name)
        X, y = [], []
        mu = torch.tensor(self.mem_mu)
        std = torch.tensor(self.mem_std).clamp_min(1e-6)
        for i in gate_idx:
            teacher = collate_responses([responses[i]], torch.device("cpu"))
            t_x = int(teacher.winner_ids[0].item())
            zs = self._row_experts(oof_logits, betas, names, i)
            s_r = set(topk_ids(zs[ref_i].unsqueeze(0), cfg.exposure_k)[0].tolist())
            u = set(s_r)
            for z in zs:
                u |= set(topk_ids(z.unsqueeze(0), cfg.candidate_m)[0].tolist())
            if t_x not in u:
                u.add(t_x)
            toks = sorted(u)
            feat_m = token_membership_features(zs, ref_index=ref_i, token_ids=toks, k=cfg.exposure_k)
            pis = predict_logistic((feat_m - mu) / std, self.mem_w, self.mem_b).tolist()
            feat_w = winner_features(
                zs, ref_index=ref_i, token_ids=toks, membership_probs=pis, k=cfg.exposure_k
            )
            labs = [1.0 if c == t_x else 0.0 for c in toks]
            X.append(feat_w)
            y.extend(labs)
        if not X or sum(y) < 5:
            self.diagnostics["winner_skip"] = "too_few"
            return
        Xw = torch.cat(X, dim=0)
        yw = torch.tensor(y, dtype=torch.float32)
        wmu, wstd = Xw.mean(0), Xw.std(0).clamp_min(1e-6)
        self.win_w, self.win_b = fit_l1_logistic((Xw - wmu) / wstd, yw, l1=cfg.gate_l1)
        self.win_mu, self.win_std = wmu.tolist(), wstd.tolist()

        # choose τ_in on val for in-set fixes among S_R
        best_tau, best_key = None, None
        best_lcb = best_d1 = best_prec = 0.0
        best_pp = 0
        rule = str(getattr(cfg, "gate_rule", "wilson")).lower()
        select = str(getattr(cfg, "winner_select", "gate")).lower()
        tau_hi = float(getattr(cfg, "winner_tau_max", 0.95))
        tau_lo = float(getattr(cfg, "winner_tau_min", 0.45))
        if tau_hi < tau_lo:
            tau_hi, tau_lo = tau_lo, tau_hi
        if select == "fixed":
            tau_grid = [tau_lo]
        else:
            tau_grid = torch.linspace(tau_hi, tau_lo, 26).tolist()
        for tau in tau_grid:
            tp = pp = 0
            d1 = 0.0
            for i in val_idx:
                teacher = collate_responses([responses[i]], torch.device("cpu"))
                t_x = int(teacher.winner_ids[0].item())
                zs = self._row_experts(oof_logits, betas, names, i)
                s_r = list(topk_ids(zs[ref_i].unsqueeze(0), cfg.exposure_k)[0].tolist())
                if not s_r:
                    continue
                feat_m = token_membership_features(zs, ref_index=ref_i, token_ids=s_r, k=cfg.exposure_k)
                pis = predict_logistic((feat_m - mu) / std, self.mem_w, self.mem_b).tolist()
                feat_w = winner_features(
                    zs, ref_index=ref_i, token_ids=s_r, membership_probs=pis, k=cfg.exposure_k
                )
                scores = predict_logistic((feat_w - wmu) / wstd, self.win_w, self.win_b)
                j = int(scores.argmax().item())
                if float(scores[j]) < tau:
                    continue
                pp += 1
                pred = s_r[j]
                if pred == t_x:
                    tp += 1
                # ΔTop-1 if we promote pred over current winner s_r[0]
                before = 1.0 if s_r[0] == t_x else 0.0
                after = 1.0 if pred == t_x else 0.0
                d1 += after - before
            if pp < max(1, int(cfg.winner_min_coverage * len(val_idx))):
                continue
            prec = tp / float(pp) if pp else 0.0
            lcb = wilson_lcb(tp, pp)
            d1 /= max(len(val_idx), 1)
            if select in {"lift_first", "fixed"}:
                # Chase Top-1: allow weak precision, never select a hurtful τ.
                if pp < max(3, int(getattr(cfg, "winner_min_labeled", 3))):
                    continue
                if prec < min(0.48, float(getattr(cfg, "winner_precision_emp", 0.50))):
                    continue
                if d1 < -1e-9:
                    continue
                # Primary: ΔTop-1; then coverage; then precision; prefer lower τ on ties.
                cov = pp / float(max(len(val_idx), 1))
                key = (d1, cov, prec, -tau)
            elif rule == "lift":
                if pp < int(getattr(cfg, "winner_min_labeled", 6)):
                    continue
                if prec < float(getattr(cfg, "winner_precision_emp", 0.62)):
                    continue
                if d1 < -1e-9:
                    continue
                key = (d1, prec, lcb, -tau)
            elif rule == "lift_any":
                if pp < max(3, int(getattr(cfg, "winner_min_labeled", 4))):
                    continue
                if prec < min(0.52, float(getattr(cfg, "winner_precision_emp", 0.55))):
                    continue
                if d1 < -1e-9:
                    continue
                key = (d1, prec, lcb, -tau)
            else:
                wilson_ok = lcb >= cfg.winner_in_lcb
                emp_ok = (
                    pp >= int(getattr(cfg, "winner_min_labeled", 6))
                    and prec >= float(getattr(cfg, "winner_precision_emp", 0.62))
                    and d1 >= -1e-9
                )
                if not (wilson_ok or emp_ok):
                    continue
                if wilson_ok and d1 < -1e-9:
                    # Wilson-only path still must not hurt Top-1 on average.
                    continue
                key = (d1 if emp_ok or rule == "lift" else lcb, lcb, prec, -tau)
            if best_key is None or key > best_key:
                best_key, best_tau = key, float(tau)
                best_lcb = lcb
                best_d1 = d1
                best_prec = prec
                best_pp = pp
        if best_tau is None:
            self.diagnostics["winner_skip"] = "no_tau_meets_precision"
            self.diagnostics["winner_fail_detail"] = {
                "val_n": len(val_idx),
                "gate_rule": rule,
                "winner_select": select,
                "winner_in_lcb": cfg.winner_in_lcb,
                "winner_precision_emp": getattr(cfg, "winner_precision_emp", None),
            }
            return
        self.tau_win_in = best_tau
        margin = float(getattr(cfg, "winner_cross_margin", 0.15))
        cross_floor = float(getattr(cfg, "winner_cross_lcb", 0.90))
        self.tau_win_cross = min(0.99, max(cross_floor, best_tau + margin))
        self.winner_enabled = True
        self.diagnostics["winner_tau_in"] = best_tau
        self.diagnostics["winner_tau_cross"] = self.tau_win_cross
        self.diagnostics["winner_val_lcb"] = best_lcb
        self.diagnostics["winner_val_d_top1"] = best_d1
        self.diagnostics["winner_val_precision"] = best_prec
        self.diagnostics["winner_val_accepted"] = best_pp
        self.diagnostics["winner_gate_rule"] = rule
        self.diagnostics["winner_select"] = select
        self.diagnostics["winner_cross_pi_min"] = float(getattr(cfg, "winner_cross_pi_min", 0.55))

    def _fit_score_beta(self, prompts, responses, oof_logits, betas, score_idx) -> float:
        cfg = self.config
        names = [s.name for s in self.expert_specs]
        ref = self.ref_name
        others = [n for n in names if n != ref]
        logits_list, scores, ids, masks = [], [], [], []
        for i in score_idx:
            teacher = collate_responses([responses[i]], torch.device("cpu"))
            p_r = F.softmax(oof_logits[ref][i] * float(betas.get(ref, 1.0)), dim=-1)
            q = None
            for n in others:
                p = F.softmax(oof_logits[n][i] * float(betas.get(n, 1.0)), dim=-1)
                w = float(self.eta.get(n, 1.0 / max(len(others), 1)))
                q = w * p if q is None else q + w * p
            if q is None:
                q = p_r
            rho = float(safe_rho(p_r.unsqueeze(0), q.unsqueeze(0), k=cfg.exposure_k, gamma_safe=cfg.gamma_safe)[0])
            rho *= float(self.kappa)
            p0 = mix_probs(p_r, q, rho)
            logits_list.append(p0.clamp_min(1e-12).log())
            scores.append(teacher.scores[0].cpu())
            ids.append(teacher.token_ids[0].cpu())
            masks.append(teacher.mask[0].cpu())
        if not logits_list:
            return 1.0
        return fit_positive_temperature(
            logits_list, scores, ids, masks,
            lo=cfg.temperature_lo, hi=cfg.temperature_hi, steps=cfg.temperature_steps,
        )

    def export_artifact(self) -> dict[str, Any]:
        art = super().export_artifact()
        art.update(
            {
                "method": "spwr_pf_tk",
                "mem_w": None if self.mem_w is None else self.mem_w.cpu(),
                "mem_b": None if self.mem_b is None else self.mem_b.cpu(),
                "mem_mu": self.mem_mu,
                "mem_std": self.mem_std,
                "swap_W": None if self.swap_W is None else self.swap_W.cpu(),
                "swap_b": None if self.swap_b is None else self.swap_b.cpu(),
                "swap_mu": self.swap_mu,
                "swap_std": self.swap_std,
                "swap_enabled": self.swap_enabled,
                "swap_mode": self.swap_mode,
                "pi_margin_min": float(self.pi_margin_min),
                "lambda_b": self.lambda_b,
                "tau_plus": self.tau_plus,
                "tau_minus": self.tau_minus,
                "lambda_h": self.config.lambda_h,
                "delta_swap": self.config.delta_swap,
                "win_w": None if self.win_w is None else self.win_w.cpu(),
                "win_b": None if self.win_b is None else self.win_b.cpu(),
                "win_mu": self.win_mu,
                "win_std": self.win_std,
                "winner_enabled": self.winner_enabled,
                "tau_win_in": self.tau_win_in,
                "tau_win_cross": self.tau_win_cross,
                "score_beta": self.score_beta,
                "candidate_m": self.config.candidate_m,
                "projection_support": self.config.projection_support,
                "eps1": self.config.eps1,
                "epsk": self.config.epsk,
                "tau_fast": self.config.tau_fast,
                "eps_proj": self.config.eps_proj,
                "enable_projection": self.config.enable_projection,
                "j_max": int(self.config.j_max),
                "swap_protect_ranks": int(self.config.swap_protect_ranks),
                "pi_insert_min": float(self.config.pi_insert_min),
                "pi_remove_max": float(self.config.pi_remove_max),
                "preserve_ref_order": bool(getattr(self.config, "preserve_ref_order", False)),
                "winner_allow_cross": bool(getattr(self.config, "winner_allow_cross", False)),
                "winner_cross_pi_min": float(getattr(self.config, "winner_cross_pi_min", 0.55)),
                "winner_cross_soft": bool(getattr(self.config, "winner_cross_soft", False)),
                "winner_cross_alpha": float(getattr(self.config, "winner_cross_alpha", 12.0)),
                "winner_cross_soft_floor": float(getattr(self.config, "winner_cross_soft_floor", 0.20)),
            }
        )
        return art

    def load_state_dict(self, state: dict[str, Any]) -> None:
        art = state.get("artifact", state)
        super().load_state_dict(state)
        self.mem_w = art.get("mem_w")
        self.mem_b = art.get("mem_b")
        self.mem_mu = art.get("mem_mu")
        self.mem_std = art.get("mem_std")
        self.swap_W = art.get("swap_W")
        self.swap_b = art.get("swap_b")
        self.swap_mu = art.get("swap_mu")
        self.swap_std = art.get("swap_std")
        self.swap_enabled = bool(art.get("swap_enabled", False))
        self.swap_mode = str(art.get("swap_mode", "classifier" if self.swap_enabled else "off"))
        self.pi_margin_min = float(art.get("pi_margin_min", getattr(self.config, "pi_margin_min", 0.05)))
        self.lambda_b = float(art.get("lambda_b", 0.0))
        self.tau_plus = float(art.get("tau_plus", 1.0))
        self.tau_minus = float(art.get("tau_minus", 0.0))
        self.win_w = art.get("win_w")
        self.win_b = art.get("win_b")
        self.win_mu = art.get("win_mu")
        self.win_std = art.get("win_std")
        self.winner_enabled = bool(art.get("winner_enabled", False))
        self.tau_win_in = float(art.get("tau_win_in", 1.0))
        self.tau_win_cross = float(art.get("tau_win_cross", 1.0))
        self.score_beta = float(art.get("score_beta", 1.0))
