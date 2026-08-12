#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${1:-outputs_hf}"
EXTRA_SET=()
if [[ "${SINGLE_GPU:-0}" == "1" ]]; then
  EXTRA_SET+=(--set 'model.victim.device="cuda:0"' --set 'model.proxy.device="cuda:0"')
fi

SUITES=(
  configs/suites/paper_init_hf.yaml
  configs/suites/paper_probe_budget_hf.yaml
  configs/suites/paper_core_hf.yaml
  configs/suites/paper_budget_split_hf.yaml
  configs/suites/paper_rank_exposure_hf.yaml
  configs/suites/paper_cross_base_hf.yaml
  configs/suites/paper_dsf_actmid_dev_hf.yaml
  configs/suites/paper_dsf_locked_b2kfix_hf.yaml
  configs/suites/paper_real_adapters_hf.yaml
  configs/suites/paper_private_asset_bench_hf.yaml
  configs/suites/paper_private_asset_budget_hf.yaml
  configs/suites/paper_bead_dsf_midd_hf.yaml
  configs/suites/paper_static_dsf_hf.yaml
  configs/suites/paper_network_hf.yaml
  configs/suites/paper_negative_hf.yaml
  configs/suites/paper_prompt_robustness_hf.yaml
  configs/suites/paper_decoding_robustness_hf.yaml
)

for suite in "${SUITES[@]}"; do
  echo "=== Running/resuming ${suite} ==="
  python -m lorasteer.cli suite --suite "${suite}" --output-root "${OUTPUT_ROOT}" --keep-going "${EXTRA_SET[@]}"
done
python -m lorasteer.cli aggregate --output-root "${OUTPUT_ROOT}"
