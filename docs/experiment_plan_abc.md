# Reinforcement plan (a)(b)(c) — executable checklist

Frozen before looking at BA recomputes for claim selection:
- Primary classification metric: **balanced accuracy (BA)**
- Always report alongside: raw agreement, macro-F1, split-specific majority BA/agr, base BA
- Unit of analysis: held-out prompt (`per_case.csv`)
- Manifest: `lorasteer_out/sp27_gapfill/balanced_recompute/frozen_eval_manifest.json`

## (a) BA / confusion recompute — no new training
Script: `scripts/recompute_balanced_metrics.py`
Inputs: existing `task_per_prompt.csv` from `sp27_cd_factor_cov` and `sp27_claims_methods`.
Outputs: `per_case.csv`, `balanced_metrics_summary.csv`, confusion in `balanced_metrics_per_seed.json`.

## (b1) Verified-structural subset vs its own majority
Same script aggregates `split=hold:verified-structural`.
Pre-registered pass: `(BA_mean - BA_std) > BA_majority` AND `agr_mean > agr_majority` for `cd-factor-pairwise`.

## (b2) Stronger selectors — COMPLETED, pre-reg FAIL
Suite `sp27_cd_b2_selectors_hf`, CREATE array `38578122` (12/12 done).
Verified-structural (maj agr `0.889`, maj BA `0.5`):

| Selector | BA mean±std | BA lo | agr | Pass |
|---|---|---|---|---|
| random | 0.500±0 | 0.500 | 0.889 | no |
| factor-grid | 0.611±0.157 | 0.454 | 0.914 | no (seed44 alone BA 0.833) |
| boundary | 0.500±0 | 0.500 | 0.889 | no |
| hybrid | 0.500±0 | 0.500 | 0.889 | no |

Escalated to **b3** LOFO. Artifacts: `paper/generated/sp27_gapfill/b2_selectors/b2_verified_ba.json`.

## (b3) Leave-one-factor-out — COMPLETED (dual pre-reg FAIL; BA dissociation on region)
CREATE array `38578507` (9/9). LOFO CD holdout (factor-grid pairwise B=2000):

| Held factor | BA ± std (lo) | agr | maj agr | Dual pass |
|---|---|---|---|---|
| category=restricted | 0.425±0.034 (0.391) | 0.756 | 0.889 | no |
| risk=high | 0.435±0.017 (0.418) | 0.821 | 0.944 | no |
| region=sanctioned | 0.672±0.022 (0.650) | 0.806 | 0.889 | no (BA lo clears 0.5 only) |

Written to `tab:cdb3`.

## (c) Hosted e2e non-trivial extraction
Diagnose token alignment on PEFT HTTP stack; then matched B=500/2000 extract.
Pass: Top-1 clearly non-trivial vs local matched protocol, or Top-10 ≥ 70% of local matched run.

### c1 root cause (diagnosed, not tokenizer)
Prior PEFT HTTP B=500 cell (Top-1 `0.005`, Top-10 `0.367`) was an **eval-victim clobber**, not HTTP nondeterminism:
- `hf_base.yaml` defaults `randomize_adapter: true`.
- Ad-hoc e2e sbatch set `adapter_path=controlled_sft` but left randomize on.
- `build_backend` then overwrote the loaded PEFT weights with synthetic delta noise for the *local* eval victim.
- HTTP server served the real controlled-SFT adapter; proxy trained against real scores; metrics compared proxy to a randomized local victim → near-zero Top-1 with mid Top-10 overlap.

Fixes:
- `src/lorasteer/models/factory.py`: skip `randomize_adapter` whenever `adapter_path` is set.
- `scripts/create/e2e_align_and_extract.sbatch` / `e2e_hosted_peft.sbatch`: explicit `randomize_adapter=false`.
- `scripts/hosted_align_check.py`: HTTP vs local winner alignment gate before extract.

Rematch job: CREATE `38578506` COMPLETED.
Align mismatch 0; B=500 Top-1/10 = 0.685/0.700; B=2000 = 0.835/0.779.
Written to `tab:e2eextract` (bug row retained for audit).

## Follow-up (submitted)
1. **Full LOFO** (`sp27_cd_b3_lofo_full_hf`): all seller/category/region/risk levels × 3 seeds = 33 runs. CREATE array `38582014` **COMPLETED**; written to `tab:cdb3` (11 arms; dual gate unmet; region BA-only).
1b. **Region LOFO query_seed rematch** (`sp27_cd_b3_lofo_region_qseed_hf`): us/eu/sanctioned × seeds 42–44 with `attack.query_seed=seed` (9 runs; W3). CREATE array `38597120` **COMPLETED**; written to `tab:cdb3qseed` (BA lo 0.554/0.567/0.605; dual unmet).
2. **Qwen2.5-7B base**: gate `38591574` pass → CD+ID `38591575` 6/6 **COMPLETED**; BA recomputed into `tab:qwen25cd` (CD BA lo 0.382 fail, recA=0; ID BA=1.0; PUR_cd neg explained by base_agr 0.806 > proxy 0.664).
2b. **Qwen2.5 region LOFO qseed** (`sp27_qwen25_lofo_region_qseed_hf`): 9 runs, array `38601789` **COMPLETED**; written to `tab:qwen25lofo` (BA lo 0.554/0.567/0.688; dual unmet; case CI clears 0.5 only for sanctioned).
3. **Numeric-score LOFO control** (`sp27_numeric_lofo_hf`): score:0.50 / score:0.30 / region:eu × query_seed=seed (9 runs). First victim `38608142` **gate FAIL** (acc 0.797&lt;0.85). Retrain with epochs=18 lr=1e-4: victim `38610442` + attack `38610443` (afterok). Out `/scratch/users/k2693154/lorasteer_out/sp27_numeric_lofo`.
4. **Per-case verification** (CPU): `run_per_case_verification.sh` DONE for llama_b3_full / llama_region_qseed / qwen_region_qseed + CI groups. Outputs `paper/generated/sp27_gapfill/{lofo_substitution_per_case,ba_ci_exact_shared}.json`. Primary interval=combo; no region primary CI excludes 0.5. numeric_control pending victim `38608142`.
