#!/usr/bin/env bash
# Submit the four P0 GPU suites on departmental nmes_gpu A100-40G (account=kcl).
set -euo pipefail
BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
REPO="${BASE}/repo"
source "${BASE}/env.sh"
cd "${REPO}"

ART="${REPO}/artifacts/tasks"
if [[ ! -d "${ART}/safety" && -d "${BASE}/artifacts/tasks/safety" ]]; then
  ART="${BASE}/artifacts/tasks"
fi
python "${REPO}/scripts/prepare_p0_query_pools.py" --root "${ART}" || true

submit() {
  local out="$1" suite="$2" name="$3"
  TIME_LIMIT="${TIME_LIMIT:-18:00:00}" MAX_PARALLEL="${MAX_PARALLEL:-3}" \
    bash "${REPO}/scripts/create/submit_suite_a10080.sh" "$out" "$suite" "$name"
}

submit "${BASE}/outputs_hf_p0_dsf_mech" "configs/suites/paper_dsf_mechanism_hf.yaml" "p0a-dsf-mech"
submit "${BASE}/outputs_hf_p0_iface_pur" "configs/suites/paper_interface_causal_hf.yaml" "p0b-iface-pur"
submit "${BASE}/outputs_hf_p0_policy_safe" "configs/suites/paper_policy_safety_budget_hf.yaml" "p0c-policy-safe"
submit "${BASE}/outputs_hf_p0_bead_fpr" "configs/suites/paper_bead_fpr_sweep_hf.yaml" "p0d-bead-fpr"
echo "Submitted P0 A/B/C/D"
