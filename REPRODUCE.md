# Reproduce the paper experiments

This release is a self-contained, resumable artifact for **LoRA-Steer + Dual-Specialist Fusion (DSF)** and the **BEAD** defense evaluation. It does **not** ship model weights, Hugging Face tokens, or trained victim adapters.

## Requirements

| Item | Requirement |
|------|-------------|
| Python | **≥ 3.10** |
| GPU (paper runs) | ≥ 1× CUDA GPU with ~24 GB (7B); 2× preferred (default configs use `cuda:0` victim / `cuda:1` proxy) |
| Disk | ~50 GB for Llama-2-7B cache + adapters + outputs |
| Network | Hugging Face Hub access for `NousResearch/Llama-2-7b-hf` (and optional Mistral/Qwen) |

Single-GPU machines: export `SINGLE_GPU=1` or use `configs/experiments/hf_base_single_gpu.yaml` as the suite default override.

## Install

```bash
cd lorasteer_ndss
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-build-isolation -e '.[hf,hosted,dev]'
```

Optional extras: `.[privacy]` (DP victims), `.[quant]` (bitsandbytes).

## One-command ladder

```bash
chmod +x scripts/reproduce.sh scripts/run_all.sh scripts/resume_all.sh
scripts/reproduce.sh smoke      # CPU tests + toy suite (minutes)
scripts/reproduce.sh prep      # prompts + Alpaca/SST-2 tasks + controlled_sft victim
scripts/reproduce.sh core      # init / probe / baseline / budget / rank / cross
scripts/reproduce.sh claim     # DSF locked + PrivateAssetBench + real adapters
scripts/reproduce.sh defenses  # BEAD midD + static defenses + network + negatives
# or:
scripts/reproduce.sh all
```

Every `suite` / `run` is **idempotent**: finished runs with `DONE.json` are skipped; incomplete runs resume from `checkpoints/latest.pt` and the SQLite oracle ledger.

## Stage details

### L0 — Environment check

```bash
python scripts/check_env.py --stage smoke
pytest -q
```

### L1 — Smoke (CPU, no HF download)

```bash
python -m lorasteer.cli suite \
  --suite configs/suites/smoke_toy.yaml \
  --output-root outputs_smoke --keep-going
```

### L2 — Prompt freeze

```bash
python -m lorasteer.cli prepare-prompts --root data/prompt_sets
```

Do not regenerate or inspect `locked_prompts.json` during method tuning.

### L3 — Controlled SFT victim (required for DSF / BEAD claim tables)

Paper claim suites load `artifacts/victims/controlled_sft/step-final`. Build it with the frozen recipe:

```bash
python scripts/prepare_real_task.py --task alpaca \
  --output-dir artifacts/tasks/alpaca --train-size 3000 --eval-size 300
python scripts/prepare_controlled_sft.py --device cuda:0
```

Recipe (also written to `artifacts/victims/controlled_sft/ladder_meta.json`):

- base model `NousResearch/Llama-2-7b-hf`
- 3000 Alpaca examples, seed `7`
- LoRA `r=8`, `alpha=16`, `dropout=0.05`, targets `q_proj`/`v_proj`
- `lr=2e-4`, `batch_size=2`, `max_length=256`, `epochs=4`
- PEFT checkpoints at steps 100 / 250 / 500 / 750 / 1500 / 3000 / 6000 / final

### L4 — Core development suites

Uses the **synthetic** randomized LoRA victim (`adapter_seed=1234`, `adapter_scale=0.7`) from `configs/experiments/hf_base.yaml` unless a suite overrides it.

```bash
scripts/reproduce.sh core
```

### L5 — Primary claim suites (DSF / PrivateAsset / real adapters)

```bash
scripts/reproduce.sh claim
```

Private-asset decision/policy/style victims are prepared by:

```bash
python scripts/prepare_private_asset_task.py --help
```

(see script docstring for asset-specific flags), then train with `scripts/train_victim_adapter.py`.

### L6 — Defenses

```bash
scripts/reproduce.sh defenses
python scripts/defense_utility.py --help   # matched benign utility / FPR / latency
```

## Aggregate and tables

```bash
python -m lorasteer.cli aggregate --output-root outputs_hf
python scripts/render_paper_artifacts.py \
  --output-root outputs_hf --figure-dir paper/generated
```

Suite ↔ paper table mapping: [`paper/experiment_map.yaml`](paper/experiment_map.yaml).

## Determinism of query selection

The coverage-aware selectors (`factor_coverage`, `factor_grid`, `boundary_coverage`, `hybrid_uncertainty_factor`) derive their RNG from `attack.query_seed` plus a salt of the stage name. In the runs reported in the paper, that salt used Python's built-in `hash()`, which is randomized per process unless `PYTHONHASHSEED` is set; the 2,000 prompts drawn from a 2,400-prompt pool therefore differed slightly between runs. The LOFO split generator (`scripts/prepare_decision_lofo_split.py`) used the same salt for the `Case-ID` field embedded in prompts.

This release replaces the salt with a process-stable CRC32 (`lorasteer.utils.hashing.stable_hash`), so reruns are now bit-for-bit reproducible in their query sets and generated splits (`tests/test_stable_hash.py`). Reruns will not select exactly the same subset as the reported runs, so selector-dependent numbers (Tables 5–7 of the paper) can differ slightly from the reported values; the per-seed spread in the paper is the right scale for that difference.

Note that `attack.query_seed` defaults to 42 and is not tied to the run `seed`: the run seed varies the proxy's adapter initialization and dropout only. To vary the query set across seeds, set `attack.query_seed` explicitly in the suite.

## Numeric-score LOFO control

The categorical LOFO results match a value-substitution baseline: the proxy answers a hidden factor value as if it were one particular seen value. In that asset the transcript says nothing about the hidden value, so substitution is roughly all the data permit. The control asks whether a base model's priors help when the hidden value has usable meaning. The asset (`lorasteer.data.numeric_decision`) replaces the risk factor with a numeric score `0.10`–`0.90` and uses a monotone private rule, approve iff `score <= tau(seller, category, region)` with `tau` in {0.25, 0.35, 0.65, 0.75}.

| Held value | Neighbours agree | `nn` BA | Order-blind expected BA | Reading |
|---|---|---|---|---|
| `score:0.50` | 18/18 cells | 1.0 | ≈0.68 | Does the proxy's substitution respect the numeric order? |
| `score:0.30` | 9/18 cells | 0.5 | ≈0.64 | Negative control: not identifiable even with the order |
| `region:eu` | – | – | 0.63 | Categorical reference inside the same asset |

On `score:0.50`, substituting the adjacent value 0.40 or 0.60 is indistinguishable from order-aware inference, case by case. What the split tests is whether the substitution the proxy makes is an adjacent one (BA near 1.0) or an arbitrary one (BA near the order-blind mean).

```bash
# login node, repo root on the cluster
bash scripts/create/submit_numeric_lofo.sh   # prepare -> train + gate victim -> 9-run suite (afterok)
# after the array finishes
python scripts/analyze_numeric_lofo.py \
  --runs "/scratch/users/$USER/lorasteer_out/sp27_numeric_lofo/runs/*" \
  --out paper/generated/sp27_gapfill/numeric_lofo_results.json
```

The victim job gates the standard evaluation set (victim accuracy ≥ 0.85, base–victim agreement ≤ 0.65) and every LOFO evaluation set (victim accuracy ≥ 0.98), and exits non-zero on failure, so the attack array never starts on a bad victim. The analysis reports, per spec: three-seed BA mean, std, and lower bound; a 95% case-bootstrap interval with one case index shared by all seeds; the order-blind expectation; and each seed's per-case agreement with every `sub:<w>` and `nn` baseline, with ties listed. Locally, `tests/test_numeric_decision.py` checks the rule properties, the splits, and the analysis on synthetic runs.

## Per-case verification

Two statements in the paper rest on less than per-case evidence. The value-substitution reading of the LOFO results rests on exact matches of three aggregate metrics. The CD and claims intervals in Appendix E are conservative bounds computed from per-seed confusion matrices (`scripts/conservative_shared_ci.py`, values in `paper/generated/sp27_gapfill/ba_ci_nested_conservative.json`). Both checks need only the exported `task_per_prompt.csv` files and run on CPU in minutes. The manifest `configs/analysis/per_case_verification.yaml` fixes the run groups and the decision thresholds; freeze it before reading any result.

**(A) Value substitution** (`scripts/verify_lofo_substitution.py`). Groups: the b3 sweep (33 runs), the Llama-2 and Qwen2.5 region reruns (9 each), and the numeric control. For every run, the held-out predictions are compared case by case with each `sub:<w>` baseline. The script also computes the best substitution chosen separately per held combination, and the share of combinations whose cases all receive one prediction. Verdicts:

| Verdict | Condition |
|---|---|
| single-substitution | one `sub:<w>` matches ≥ 95% of held-out cases |
| cellwise-substitution | otherwise, per-combination best `w` matches ≥ 95% |
| not-substitution | neither |

The paper's claim holds for a group if every run is single- or cellwise-substitution. Where the reading is not confirmed, the text must say so.

**(B) Exact intervals** (`scripts/exact_shared_ci.py`). For the CD selectors, the claims methods, and the Qwen2.5 CD/ID runs, each bootstrap draw resamples one set of case indices shared by all seeds. A second interval resamples whole attribute combinations. The output lists each exact interval next to the conservative one reported in the paper.

Both scripts report a combination-level interval and a case-level one. The **combination-level interval is the primary interval** (`primary_interval: combo` in the manifest), fixed before any per-case result was read. Cases within a held combination share their label and, under substitution, their prediction, so cases are not independent units. Outputs carry `BA_ci95_primary` and `primary_excludes_chance`.

With only 18 held combinations, of which 2–4 are approvals on the region splits, the combination-level intervals are much wider than the case-level ones. Assuming the region predictions match substitution exactly, the case-level intervals reproduce the exported ones within 0.005, and the combination-level intervals are:

| Region holdout | BA | Approve combinations | Case-level 95% | Combination-level 95% |
|---|---|---|---|---|
| us (Llama-2, Qwen2.5) | 0.554 | 4 | [0.46, 0.65] | [0.36, 0.87] |
| eu (Llama-2, Qwen2.5) | 0.567 | 3 | [0.45, 0.69] | [0.32, 0.94] |
| sanctioned (Llama-2 rerun) | 0.656 | 2 | [0.50, 0.81] | [0.34, 0.97] |
| sanctioned (Qwen2.5) | 0.688 | 2 | [0.54, 0.84] | [0.38, 1.00] |

Under the primary interval, no region holdout is distinguishable from chance. These are previews computed from the rule; the verification run replaces them with values from the exported predictions.

```bash
# cluster repo root; LORASTEER_SCRATCH defaults to /scratch/users/$USER/lorasteer_out
bash scripts/create/run_per_case_verification.sh
# only the numeric control, once its array has finished
LOFO_GROUPS="numeric_control" CI_GROUPS="" bash scripts/create/run_per_case_verification.sh
```

Outputs are written to `paper/generated/sp27_gapfill/lofo_substitution_per_case.json` and `ba_ci_exact_shared.json`. A group whose runs are absent is listed under `missing`, and the script exits non-zero. `tests/test_per_case_verification.py` checks verdicts, alignment, and intervals on synthetic runs built from real split files.

## What is intentionally excluded

| Item | Why |
|------|-----|
| Base LM weights | License / size; download from Hugging Face |
| Pretrained victims under `artifacts/victims/` | Regenerated by scripts above |
| Author HPC submit scripts | Optional ops only: `scripts/create/` |
| Hosted endpoint PoC | Requires owned endpoint + `LORASTEER_AUTHORIZED_ENDPOINT=1` |
| 70B / DP optional tables | Marked optional in `experiment_map.yaml` |

## Safety

Hosted evaluation is disabled by default. Enable only for author-owned endpoints after setting the config acknowledge flag and `LORASTEER_AUTHORIZED_ENDPOINT=1`.
