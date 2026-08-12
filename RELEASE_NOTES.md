# Release notes — v1.0.0

Portable reproduction release for LoRA-Steer + DSF + PrivateAssetBench + BEAD.

## Added

- `REPRODUCE.md` — staged reproduction ladder (smoke → prep → core → claim → defenses)
- `scripts/reproduce.sh` — one-command stage runner
- `scripts/prepare_controlled_sft.py` — rebuilds the paper `controlled_sft` victim from Alpaca
- `scripts/check_env.py` — environment / dependency / asset gate
- `scripts/pack_release.sh` — builds a clean release tree + `MANIFEST_SHA256.txt` + `.tar.gz`
- `configs/experiments/hf_base_single_gpu.yaml` — single-GPU defaults
- Suite CLI `--set` overrides applied to every expanded run (enables `SINGLE_GPU=1`)
- Refreshed `paper/experiment_map.yaml` for current paper tables

## Changed

- `README.md` / `QUICKSTART_CN.md` / `Makefile` / `scripts/run_all.sh` point at the current claim suites
- Package version `1.0.0`
- Author cluster helpers under `scripts/create/` are optional ops (see `OPS_NOTE.md`); omitted from packed release

## Not shipped (by design)

- Base LM weights and Hugging Face tokens
- `artifacts/victims/*` (regenerate with prep scripts)
- Run outputs under `outputs*`
- Site-specific submit / sync scripts
