# LoRADSF (release)

Portable, resumable implementation of LoRA-Steer, Dual-Specialist Fusion (DSF), PrivateAssetBench, and BEAD experiments from the accompanying paper.

**Start here for reproduction:** [REPRODUCE.md](REPRODUCE.md)

## Scope

- **Toy backend**: CPU-only smoke tests (no downloads).
- **Hugging Face backend**: causal LMs + PEFT LoRA for paper-scale runs.

The release does **not** include model weights, API credentials, or pretrained victims. Build victims with the scripts below.

## Install

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-build-isolation -e '.[hf,hosted,dev]'
```

Python **≥ 3.10** is required.

## Quick verification

```bash
python scripts/check_env.py --stage smoke
pytest -q
scripts/reproduce.sh smoke
```

## Reproduction ladder

```bash
scripts/reproduce.sh prep       # prompts + Alpaca/SST-2 + controlled_sft
scripts/reproduce.sh core       # development suites (synthetic victim)
scripts/reproduce.sh claim      # DSF locked + PrivateAsset + real adapters
scripts/reproduce.sh defenses   # BEAD midD + static + network + negatives
# or: scripts/reproduce.sh all
```

Single GPU:

```bash
SINGLE_GPU=1 scripts/reproduce.sh core
```

Full sequential resume:

```bash
scripts/run_all.sh outputs_hf
# identical / resumable:
scripts/resume_all.sh outputs_hf
```

## Prepare the controlled SFT victim

Claim suites load `artifacts/victims/controlled_sft/step-final`:

```bash
python scripts/prepare_real_task.py --task alpaca \
  --output-dir artifacts/tasks/alpaca --train-size 3000 --eval-size 300
python scripts/prepare_controlled_sft.py --device cuda:0
```

## Aggregate

```bash
python -m lorasteer.cli aggregate --output-root outputs_hf
python scripts/render_paper_artifacts.py \
  --output-root outputs_hf --figure-dir paper/generated
```

Table ↔ suite map: [paper/experiment_map.yaml](paper/experiment_map.yaml).

## Pack a clean release tree

```bash
scripts/pack_release.sh /tmp/LoRADSF_release
```

Omits `artifacts/`, `outputs*/`, site ops under `scripts/create/`, and `paper/generated/`.

## Safety

Hosted PoC is off by default. Enable only for author-owned endpoints with `LORASTEER_AUTHORIZED_ENDPOINT=1` and the config acknowledge flag.

See also: [ARTIFACT.md](ARTIFACT.md), [RUN_MATRIX.md](RUN_MATRIX.md), [QUICKSTART_CN.md](QUICKSTART_CN.md).

## Code Ocean (Reproducible Run)

The capsule runs `./run`, which calls `reproduce_cpu.sh` (if asked for a file to run, choose `reproduce_cpu.sh`; CPU only, under a minute): unit and regression tests, the
coverage-gap simulation, the structured-learner attackers on the CD, LOFO, and numeric
splits, the wide decision asset with its natural-coverage splits, and the toy smoke suite.
Outputs go to `/results`, together with the GPU-run summaries in `results/`.
Environment: Python >= 3.10 with the packages in `requirements-cpu.txt` (`torch` CPU, `numpy`, `scipy`,
`pandas`, `pyyaml`, `tqdm`, `scikit-learn`, `matplotlib`, `pytest`); if any is missing, `reproduce_cpu.sh`
installs it with pip, which needs internet access during the run. LLM victims and attacks need a CUDA GPU
and Hugging Face weights; see `REPRODUCE.md`.
