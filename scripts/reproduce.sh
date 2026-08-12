#!/usr/bin/env bash
# Portable reproduction ladder for the LoRA-Steer + DSF release.
# Stages: smoke | prep | core | claim | defenses | all
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGE="${1:-smoke}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_hf}"
GPU_CONFIG="${GPU_CONFIG:-configs/experiments/hf_base.yaml}"
if [[ "${SINGLE_GPU:-0}" == "1" ]]; then
  GPU_CONFIG="configs/experiments/hf_base_single_gpu.yaml"
fi

run_suite() {
  local suite="$1"
  echo "=== suite ${suite} ==="
  local extra=()
  if [[ "${SINGLE_GPU:-0}" == "1" ]]; then
    extra+=(--set 'model.victim.device="cuda:0"' --set 'model.proxy.device="cuda:0"')
  fi
  python -m lorasteer.cli suite --suite "${suite}" --output-root "${OUTPUT_ROOT}" --keep-going "${extra[@]}"
}

case "${STAGE}" in
  smoke)
    python scripts/check_env.py --stage smoke
    python -m pytest -q
    python -m lorasteer.cli suite \
      --suite configs/suites/smoke_toy.yaml \
      --output-root outputs_smoke \
      --keep-going
    echo "SMOKE OK"
    ;;
  prep)
    python scripts/check_env.py --stage core
    python -m lorasteer.cli prepare-prompts --root data/prompt_sets
    python scripts/prepare_real_task.py --task alpaca \
      --output-dir artifacts/tasks/alpaca --train-size 3000 --eval-size 300
    python scripts/prepare_real_task.py --task sst2 \
      --output-dir artifacts/tasks/sst2 --train-size 3000 --eval-size 300
    python scripts/prepare_controlled_sft.py --device "${DEVICE:-cuda:0}"
    echo "PREP OK"
    ;;
  core)
    python scripts/check_env.py --stage core
    run_suite configs/suites/paper_init_hf.yaml
    run_suite configs/suites/paper_probe_budget_hf.yaml
    run_suite configs/suites/paper_core_hf.yaml
    run_suite configs/suites/paper_budget_split_hf.yaml
    run_suite configs/suites/paper_rank_exposure_hf.yaml
    run_suite configs/suites/paper_cross_base_hf.yaml
    python -m lorasteer.cli aggregate --output-root "${OUTPUT_ROOT}"
    echo "CORE OK (defaults_config=${GPU_CONFIG} via suite YAMLs)"
    ;;
  claim)
    python scripts/check_env.py --stage claim
    run_suite configs/suites/paper_dsf_actmid_dev_hf.yaml
    run_suite configs/suites/paper_dsf_locked_b2kfix_hf.yaml
    run_suite configs/suites/paper_private_asset_bench_hf.yaml
    run_suite configs/suites/paper_private_asset_budget_hf.yaml
    run_suite configs/suites/paper_real_adapters_hf.yaml
    python -m lorasteer.cli aggregate --output-root "${OUTPUT_ROOT}"
    echo "CLAIM OK"
    ;;
  defenses)
    python scripts/check_env.py --stage claim
    run_suite configs/suites/paper_bead_dsf_midd_hf.yaml
    run_suite configs/suites/paper_static_dsf_hf.yaml
    run_suite configs/suites/paper_network_hf.yaml
    run_suite configs/suites/paper_negative_hf.yaml
    python -m lorasteer.cli aggregate --output-root "${OUTPUT_ROOT}"
    echo "DEFENSES OK"
    ;;
  all)
    "$0" smoke
    "$0" prep
    "$0" core
    "$0" claim
    "$0" defenses
    ;;
  *)
    echo "Usage: $0 {smoke|prep|core|claim|defenses|all}"
    echo "Env: OUTPUT_ROOT=outputs_hf SINGLE_GPU=1 DEVICE=cuda:0"
    exit 2
    ;;
esac
