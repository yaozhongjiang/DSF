"""SPWR-RC: rank-constrained coarse calibration on a pairwise checkpoint."""
from __future__ import annotations

import math
import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn.functional as F

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.oracle.types import OracleResponse

from .common import collate_responses
from .spwr_rc_losses import (
    coarse_kl_loss,
    membership_gap,
    membership_repair_loss,
    top1_gap,
    winner_repair_loss,
)


@dataclass
class SPWRRCConfig:
    # Calibration optimizer
    lr: float = 1e-5
    batch_size: int = 8
    epochs: int = 2
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    lambda_p: float = 1e-6

    # Interface mode: G (global logprob), L (local), S (score)
    api_mode: str = "G"
    exposure_k: int = 10  # Top-k membership / overlap protection

    # Split fractions over full cache
    train_fraction: float = 0.80
    guard_fraction: float = 0.10
    # remainder → temp

    # Constraint floors
    alpha_1: float = 0.25
    alpha_k: float = 0.25
    mu_1_max: float = 0.25
    mu_k_max: float = 0.15
    m_1_max: float = 0.30
    eps_tie: float = 1e-4

    # Repair weights
    lambda_1: float = 0.10
    lambda_k: float = 0.10

    # Projection / acceptance
    active_threshold: float = 0.05
    max_active_constraints: int = 32
    trust_radius_scale: float = 1e-3
    backtrack_factor: float = 0.5
    max_backtrack: int = 5
    eps_guard_t1: float = 0.0
    eps_guard_tk: float = 0.0
    # First round: require non-worsening coarse on guard (ε_C≈0 → strict <).
    eps_guard_kl: float = 0.0
    guard_eval_prompts: int = 64
    constraint_penalty: float = 5.0  # soft barrier aiding projection

    # Temperature stage
    fit_temperature: bool = True
    temperature_lo: float = 0.25
    temperature_hi: float = 4.0
    temperature_steps: int = 40


class SPWRRCTrainer:
    """Calibrate θ_rank under token-level Top-1 / Top-k preservation constraints."""

    def __init__(self, backend: LanguageModelBackend, config: SPWRRCConfig):
        self.backend = backend
        self.config = config
        self.reference = {
            name: parameter.detach().clone()
            for name, parameter in backend.trainable_named_parameters()
        }
        self.optimizer = torch.optim.AdamW(
            backend.trainable_parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.steps = 0
        self.beta = 1.0
        self._rank_norm = self._param_l2(self.reference)
        # Per-index metadata filled in fit()
        self._meta: dict[int, dict[str, Any]] = {}
        self._splits: dict[str, list[int]] = {"train": [], "guard": [], "temp": []}
        self._rank_t1 = 0.0
        self._rank_tk = 0.0
        self._best = {
            "coarse_kl": float("inf"),
            "state": None,
            "beta": 1.0,
            "t1": 0.0,
            "tk": 0.0,
        }

    def _param_l2(self, snapshot: dict[str, torch.Tensor] | None = None) -> float:
        total = 0.0
        named = self.backend.trainable_named_parameters()
        for name, parameter in named:
            tensor = snapshot[name] if snapshot is not None else parameter.detach()
            total += float(tensor.float().pow(2).sum().cpu())
        return math.sqrt(max(total, 1e-12))

    def _parameter_reg(self) -> torch.Tensor:
        terms = []
        for name, parameter in self.backend.trainable_named_parameters():
            ref = self.reference[name].to(parameter.device, dtype=parameter.dtype)
            terms.append((parameter - ref).pow(2).sum())
        return torch.stack(terms).sum()

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "reference": {k: v.cpu() for k, v in self.reference.items()},
            "steps": self.steps,
            "beta": self.beta,
            "meta": self._meta,
            "splits": self._splits,
            "rank_t1": self._rank_t1,
            "rank_tk": self._rank_tk,
            "best": {
                **self._best,
                "state": None
                if self._best["state"] is None
                else {k: v.cpu() for k, v in self._best["state"].items()},
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.reference = {k: v.clone() for k, v in state["reference"].items()}
        self.steps = int(state.get("steps", 0))
        self.beta = float(state.get("beta", 1.0))
        self._meta = {int(k): v for k, v in state.get("meta", {}).items()}
        self._splits = state.get("splits", self._splits)
        self._rank_t1 = float(state.get("rank_t1", 0.0))
        self._rank_tk = float(state.get("rank_tk", 0.0))
        best = state.get("best", {})
        snap = best.get("state")
        self._best = {
            "coarse_kl": float(best.get("coarse_kl", float("inf"))),
            "state": None if snap is None else {k: v.clone() for k, v in snap.items()},
            "beta": float(best.get("beta", 1.0)),
            "t1": float(best.get("t1", 0.0)),
            "tk": float(best.get("tk", 0.0)),
        }

    def _snapshot_params(self) -> dict[str, torch.Tensor]:
        return {
            name: parameter.detach().clone()
            for name, parameter in self.backend.trainable_named_parameters()
        }

    def _load_params(self, snapshot: dict[str, torch.Tensor]) -> None:
        for name, parameter in self.backend.trainable_named_parameters():
            parameter.data.copy_(snapshot[name].to(parameter.device, dtype=parameter.dtype))

    def _flat_params(self) -> torch.Tensor:
        return torch.nn.utils.parameters_to_vector(self.backend.trainable_parameters())

    def _assign_flat(self, flat: torch.Tensor) -> None:
        torch.nn.utils.vector_to_parameters(flat, self.backend.trainable_parameters())

    def _build_splits(self, n: int, seed: int) -> None:
        order = list(range(n))
        random.Random(seed + 17).shuffle(order)
        n_train = int(round(n * self.config.train_fraction))
        n_guard = int(round(n * self.config.guard_fraction))
        n_train = min(max(n_train, 1), n - 2) if n >= 3 else max(n - 1, 1)
        n_guard = min(max(n_guard, 1), n - n_train - 1) if n - n_train >= 2 else max(n - n_train, 0)
        self._splits = {
            "train": order[:n_train],
            "guard": order[n_train : n_train + n_guard],
            "temp": order[n_train + n_guard :],
        }
        if not self._splits["temp"]:
            self._splits["temp"] = list(self._splits["guard"][: max(1, len(self._splits["guard"]) // 2)])

    @torch.no_grad()
    def _annotate_rank_sets(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
    ) -> None:
        cfg = self.config
        k = cfg.exposure_k
        self._meta = {}
        # Evaluate rank checkpoint metrics on guard
        for start in range(0, len(prompts), cfg.batch_size):
            idx = list(range(start, min(len(prompts), start + cfg.batch_size)))
            batch_p = [prompts[i] for i in idx]
            batch_r = [responses[i] for i in idx]
            encoded = self.backend.encode(batch_p)
            logits = self.backend.next_token_logits(encoded, no_grad=True).float()
            teacher = collate_responses(batch_r, logits.device)
            pred = logits.argmax(dim=-1)
            topk = torch.topk(logits, k=min(k, logits.shape[-1]), dim=-1).indices
            for row, index in enumerate(idx):
                winner = int(teacher.winner_ids[row].item())
                victim_ids = teacher.token_ids[row, teacher.mask[row]].tolist()
                pred_top = set(int(t) for t in topk[row].tolist())
                recovered = [c for c in victim_ids if c in pred_top]
                missing = [c for c in victim_ids if c not in pred_top]
                # reference gaps
                g1 = float(top1_gap(logits[row : row + 1], teacher.winner_ids[row : row + 1])[0].item())
                mu1 = min(cfg.alpha_1 * max(g1, 0.0), cfg.mu_1_max) if pred[row].item() == winner else 0.0
                mu_k: dict[int, float] = {}
                for c in recovered:
                    gap = float(
                        membership_gap(logits[row : row + 1], torch.tensor([c], device=logits.device), k=k)[0].item()
                    )
                    mu_k[c] = min(cfg.alpha_k * max(gap, 0.0), cfg.mu_k_max)
                self._meta[index] = {
                    "winner": winner,
                    "victim_ids": victim_ids,
                    "recovered": recovered,
                    "missing": missing,
                    "is_top1_ok": bool(int(pred[row].item()) == winner),
                    "mu1": mu1,
                    "mu_k": mu_k,
                }

    @torch.no_grad()
    def _agreement_stats(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        indices: Sequence[int],
    ) -> tuple[float, float, float]:
        if not indices:
            return 0.0, 0.0, 0.0
        cfg = self.config
        k = cfg.exposure_k
        t1 = 0
        tk_sum = 0.0
        kl_vals = []
        for start in range(0, len(indices), cfg.batch_size):
            batch_idx = list(indices[start : start + cfg.batch_size])
            batch_p = [prompts[i] for i in batch_idx]
            batch_r = [responses[i] for i in batch_idx]
            encoded = self.backend.encode(batch_p)
            logits = self.backend.next_token_logits(encoded, no_grad=True).float()
            teacher = collate_responses(batch_r, logits.device)
            pred = logits.argmax(dim=-1)
            topk = torch.topk(logits, k=min(k, logits.shape[-1]), dim=-1).indices
            t1 += int((pred == teacher.winner_ids).sum().item())
            for row in range(len(batch_idx)):
                victim = set(int(t) for t in teacher.token_ids[row, teacher.mask[row]].tolist())
                # Top-10 overlap style: intersection with victim top-k_x vs proxy top-k
                # Use min(k, |victim|) denominator like evaluation top10_overlap approx
                proxy_set = set(int(t) for t in topk[row].tolist())
                inter = len(victim & proxy_set)
                denom = max(min(k, len(victim)), 1)
                tk_sum += inter / float(denom)
            kl_vals.append(float(coarse_kl_loss(logits, teacher, mode=cfg.api_mode).item()))
        n = max(len(indices), 1)
        return t1 / n, tk_sum / n, float(sum(kl_vals) / max(len(kl_vals), 1))

    def _constraint_values(
        self,
        logits: torch.Tensor,
        indices: Sequence[int],
    ) -> list[tuple[str, int, torch.Tensor]]:
        """Return list of (kind, index, g_tensor_scalar) for protectable tokens."""
        cfg = self.config
        out: list[tuple[str, int, torch.Tensor]] = []
        for row, index in enumerate(indices):
            meta = self._meta[index]
            if meta["is_top1_ok"]:
                g = top1_gap(logits[row : row + 1], torch.tensor([meta["winner"]], device=logits.device))[0]
                out.append(("t1", index, g - meta["mu1"]))
            for c, mu in meta["mu_k"].items():
                g = membership_gap(
                    logits[row : row + 1],
                    torch.tensor([c], device=logits.device),
                    k=cfg.exposure_k,
                )[0]
                out.append((f"tk:{c}", index, g - mu))
        return out

    def _project_delta(
        self,
        delta0: torch.Tensor,
        constraint_grads: list[torch.Tensor],
        gaps: list[torch.Tensor],
    ) -> torch.Tensor:
        """Dual QP projection onto linearized active constraints."""
        if not constraint_grads:
            return delta0
        # AΔ >= b with b = -g (want g+∇g·Δ >= 0 ⇒ ∇g·Δ >= -g)
        device = delta0.device
        n = len(constraint_grads)
        grads = [g.detach().float().reshape(-1) for g in constraint_grads]
        gvals = torch.stack([g.detach().float().reshape(()) for g in gaps])
        A_delta = torch.stack([(g * delta0.float().reshape(-1)).sum() for g in grads])
        b = -gvals
        # Gram
        G = torch.zeros(n, n, device=device, dtype=torch.float32)
        for i in range(n):
            for j in range(i, n):
                val = (grads[i] * grads[j]).sum()
                G[i, j] = val
                G[j, i] = val
        G = G + 1e-6 * torch.eye(n, device=device)
        rhs = b - A_delta
        # Projected gradient ascent on λ >= 0
        lam = torch.zeros(n, device=device, dtype=torch.float32)
        for _ in range(50):
            grad = rhs - G @ lam
            lam = (lam + 0.5 * grad).clamp_min(0.0)
        corr = torch.zeros_like(delta0.float().reshape(-1))
        for weight, g in zip(lam.tolist(), grads, strict=True):
            if weight > 0:
                corr = corr + float(weight) * g
        projected = delta0.float().reshape(-1) + corr
        # trust radius
        radius = self.config.trust_radius_scale * max(self._rank_norm, 1.0)
        norm = projected.norm().clamp_min(1e-12)
        if float(norm) > radius:
            projected = projected * (radius / norm)
        return projected.to(dtype=delta0.dtype).view_as(delta0)

    def _batch_objective(
        self,
        logits: torch.Tensor,
        teacher,
        indices: Sequence[int],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = self.config
        error_mask = torch.tensor(
            [not self._meta[i]["is_top1_ok"] for i in indices],
            device=logits.device,
            dtype=torch.bool,
        )
        # pad missing ids
        max_m = max((len(self._meta[i]["missing"]) for i in indices), default=0)
        if max_m == 0:
            missing_ids = torch.zeros(len(indices), 0, dtype=torch.long, device=logits.device)
            missing_mask = torch.zeros(len(indices), 0, dtype=torch.bool, device=logits.device)
        else:
            missing_ids = torch.zeros(len(indices), max_m, dtype=torch.long, device=logits.device)
            missing_mask = torch.zeros(len(indices), max_m, dtype=torch.bool, device=logits.device)
            for row, index in enumerate(indices):
                miss = self._meta[index]["missing"]
                if miss:
                    missing_ids[row, : len(miss)] = torch.tensor(miss, device=logits.device)
                    missing_mask[row, : len(miss)] = True

        if cfg.api_mode in {"G", "L"}:
            coarse = coarse_kl_loss(logits, teacher, mode=cfg.api_mode)
        else:
            from .spwr_rc_losses import finite_margin_score_loss

            coarse = finite_margin_score_loss(logits, teacher)

        repair1 = winner_repair_loss(logits, teacher, error_mask, margin_max=cfg.m_1_max)
        repairk = membership_repair_loss(
            logits, missing_ids, missing_mask, k=cfg.exposure_k, eps_tie=cfg.eps_tie
        )
        reg = self._parameter_reg()

        # Soft barrier on violated protect constraints (helps before/with projection)
        barrier = logits.sum() * 0.0
        for _, _, g in self._constraint_values(logits, indices):
            barrier = barrier + F.relu(-g).pow(2)
        if isinstance(barrier, torch.Tensor) and barrier.ndim == 0:
            pass
        else:
            barrier = barrier  # already scalar

        total = (
            coarse
            + cfg.lambda_1 * repair1
            + cfg.lambda_k * repairk
            + cfg.lambda_p * reg
            + cfg.constraint_penalty * barrier
        )
        metrics = {
            "coarse": float(coarse.detach().cpu()),
            "repair1": float(repair1.detach().cpu()),
            "repairk": float(repairk.detach().cpu()),
            "reg": float(reg.detach().cpu()),
            "barrier": float(barrier.detach().cpu()) if torch.is_tensor(barrier) else float(barrier),
        }
        return total, metrics

    def fit(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        *,
        callback: Callable[[int, dict[str, float], int, int], None] | None = None,
        start_epoch: int = 0,
        start_batch: int = 0,
        shuffle_seed: int = 0,
    ) -> dict[str, float]:
        if len(prompts) != len(responses):
            raise ValueError("prompts/responses length mismatch")
        n = len(prompts)
        if not self._splits["train"] or len(self._meta) != n:
            self._build_splits(n, shuffle_seed)
            # Annotate under current θ which is θ_rank at stage entry
            self._annotate_rank_sets(prompts, responses)
            self._rank_t1, self._rank_tk, rank_kl = self._agreement_stats(
                prompts, responses, self._splits["guard"]
            )
            self._best.update({"coarse_kl": rank_kl, "t1": self._rank_t1, "tk": self._rank_tk})
            self._best["state"] = self._snapshot_params()

        train_idx = list(self._splits["train"])
        guard_idx = list(self._splits["guard"])
        last: dict[str, float] = {}
        batches_per_epoch = max(1, math.ceil(len(train_idx) / self.config.batch_size))

        for epoch in range(start_epoch, self.config.epochs):
            order = list(train_idx)
            random.Random(shuffle_seed + epoch * 1009).shuffle(order)
            batch_index = 0
            for start in range(0, len(order), self.config.batch_size):
                if epoch == start_epoch and batch_index < start_batch:
                    batch_index += 1
                    continue
                indices = order[start : start + self.config.batch_size]
                batch_p = [prompts[i] for i in indices]
                batch_r = [responses[i] for i in indices]
                encoded = self.backend.encode(batch_p)
                logits = self.backend.next_token_logits(encoded, no_grad=False).float()
                teacher = collate_responses(batch_r, logits.device)
                total, metrics = self._batch_objective(logits, teacher, indices)
                if not torch.isfinite(total):
                    batch_index += 1
                    continue

                # Snapshot for backtracking / rejected Adam moment rollback
                params_before = self._snapshot_params()
                opt_before = self.optimizer.state_dict()
                flat_before = self._flat_params().detach().clone()

                self.optimizer.zero_grad(set_to_none=True)
                total.backward(retain_graph=True)
                torch.nn.utils.clip_grad_norm_(self.backend.trainable_parameters(), self.config.grad_clip)

                # Proposed Adam step → Δ0
                self.optimizer.step()
                opt_after = self.optimizer.state_dict()
                flat_after = self._flat_params().detach().clone()
                delta0 = flat_after - flat_before

                # Active constraint grads at pre-step point (restore, recompute)
                self._load_params(params_before)
                encoded = self.backend.encode(batch_p)
                logits = self.backend.next_token_logits(encoded, no_grad=False).float()
                cons = self._constraint_values(logits, indices)
                # rank by how close/negative
                scored = []
                for kind, index, g in cons:
                    scored.append((float(g.detach().cpu()), kind, index, g))
                scored.sort(key=lambda x: x[0])
                active = [item for item in scored if item[0] <= self.config.active_threshold][
                    : self.config.max_active_constraints
                ]

                grads = []
                gaps = []
                for _, _, _, g in active:
                    grad_list = torch.autograd.grad(
                        g, self.backend.trainable_parameters(), retain_graph=True, allow_unused=True
                    )
                    flat_g = []
                    for parameter, grad in zip(self.backend.trainable_parameters(), grad_list, strict=True):
                        if grad is None:
                            flat_g.append(torch.zeros_like(parameter).reshape(-1))
                        else:
                            flat_g.append(grad.reshape(-1))
                    grads.append(torch.cat(flat_g))
                    gaps.append(g.detach())

                delta_star = self._project_delta(delta0, grads, gaps)

                # Guard backtracking on applying delta_star
                accepted = False
                eta = 1.0
                metrics_out = dict(metrics)
                if not hasattr(self, "_current_guard_kl"):
                    self._current_guard_kl = float(self._best["coarse_kl"])
                for bt in range(self.config.max_backtrack + 1):
                    self._load_params(params_before)
                    self._assign_flat(flat_before + eta * delta_star)
                    guard_sample = guard_idx[: self.config.guard_eval_prompts]
                    t1, tk, ckl = self._agreement_stats(prompts, responses, guard_sample)
                    ok_rank = (
                        t1 >= self._rank_t1 - self.config.eps_guard_t1
                        and tk >= self._rank_tk - self.config.eps_guard_tk
                    )
                    # Require coarse improvement vs last accepted (design §11).
                    ok_kl = ckl < self._current_guard_kl - self.config.eps_guard_kl
                    if ok_rank and ok_kl:
                        # Accepted: keep Adam moments from the proposed step.
                        self.optimizer.load_state_dict(opt_after)
                        accepted = True
                        self._current_guard_kl = ckl
                        metrics_out.update(
                            {
                                "guard_t1": t1,
                                "guard_tk": tk,
                                "guard_kl": ckl,
                                "eta": eta,
                                "backtrack": float(bt),
                                "active": float(len(active)),
                            }
                        )
                        if (
                            ckl + self.config.eps_guard_kl < self._best["coarse_kl"]
                            and t1 >= self._rank_t1
                            and tk >= self._rank_tk
                        ):
                            self._best = {
                                "coarse_kl": ckl,
                                "state": self._snapshot_params(),
                                "beta": self.beta,
                                "t1": t1,
                                "tk": tk,
                            }
                        break
                    eta *= self.config.backtrack_factor
                if not accepted:
                    self._load_params(params_before)
                    self.optimizer.load_state_dict(opt_before)
                    metrics_out.update({"rejected": 1.0, "active": float(len(active))})
                else:
                    metrics_out["rejected"] = 0.0

                self.steps += 1
                last = {"total": float(total.detach().cpu()), **metrics_out}
                if callback:
                    callback(self.steps, last, epoch, batch_index + 1)
                batch_index += 1
            start_batch = 0

            # Full guard check each epoch
            t1, tk, ckl = self._agreement_stats(prompts, responses, guard_idx)
            if t1 >= self._rank_t1 and tk >= self._rank_tk and ckl <= self._best["coarse_kl"]:
                self._best = {
                    "coarse_kl": ckl,
                    "state": self._snapshot_params(),
                    "beta": self.beta,
                    "t1": t1,
                    "tk": tk,
                }

        # Restore best feasible checkpoint
        if self._best["state"] is not None:
            self._load_params(self._best["state"])

        if self.config.fit_temperature and self._splits["temp"]:
            self.beta = self._fit_temperature(prompts, responses, self._splits["temp"])
            self._best["beta"] = self.beta
            last["beta"] = self.beta
        return last

    @torch.no_grad()
    def _fit_temperature(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        indices: Sequence[int],
    ) -> float:
        """Grid-search positive β minimizing coarse KL on temp split."""
        cfg = self.config
        # Cache logits once
        all_logits = []
        all_teacher = []
        for start in range(0, len(indices), cfg.batch_size):
            batch_idx = indices[start : start + cfg.batch_size]
            encoded = self.backend.encode([prompts[i] for i in batch_idx])
            logits = self.backend.next_token_logits(encoded, no_grad=True).float()
            teacher = collate_responses([responses[i] for i in batch_idx], logits.device)
            all_logits.append(logits.cpu())
            all_teacher.append(
                {
                    "token_ids": teacher.token_ids.cpu(),
                    "scores": teacher.scores.cpu(),
                    "mask": teacher.mask.cpu(),
                    "winner_ids": teacher.winner_ids.cpu(),
                }
            )
        betas = torch.linspace(cfg.temperature_lo, cfg.temperature_hi, cfg.temperature_steps)
        best_beta = 1.0
        best_kl = float("inf")
        for beta in betas.tolist():
            kl_sum = 0.0
            n = 0
            for logits_cpu, tdict in zip(all_logits, all_teacher, strict=True):
                logits = (logits_cpu * float(beta)).to(self.backend.device)
                from .common import TeacherBatch

                teacher = TeacherBatch(
                    token_ids=tdict["token_ids"].to(self.backend.device),
                    scores=tdict["scores"].to(self.backend.device),
                    mask=tdict["mask"].to(self.backend.device),
                    winner_ids=tdict["winner_ids"].to(self.backend.device),
                )
                kl_sum += float(coarse_kl_loss(logits, teacher, mode=cfg.api_mode).item())
                n += 1
            kl = kl_sum / max(n, 1)
            if kl < best_kl:
                best_kl = kl
                best_beta = float(beta)
        return best_beta
