#!/bin/bash -l
#SBATCH --job-name=numeric_endpoint_gate
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Gate the existing numeric-score victim on the two endpoint LOFO evaluation sets
# (score 0.10 and 0.90) before any attack runs; a failure exits non-zero so the
# attack array (afterok) never starts. No retraining: the victim was trained on the
# full numeric task and already passed the interior holdout gates.
set -euo pipefail
USR="${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export HF_HOME="${USR}/hf_cache" HUGGINGFACE_HUB_CACHE="${USR}/hf_cache/hub" TRANSFORMERS_CACHE="${USR}/hf_cache/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="${USR}/lorasteer_tmp"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
module load cuda 2>/dev/null || true
cd "${REPO}"
MODEL="${VICTIM_MODEL:-NousResearch/Llama-2-7b-hf}"
VICTIM="artifacts/victims/decision_numeric"
ROOT="${ENDPOINT_ROOT:-artifacts/tasks/decision_numeric_endpoint}"
[[ -f "${VICTIM}/adapter_config.json" ]] || { echo "missing ${VICTIM}; run train_decision_numeric.sbatch first"; exit 1; }
for d in "${ROOT}"/lofo_*; do
  echo "=== gate: $(basename "${d}") ==="
  # Held-out labels are single-class here, so only victim accuracy is gated.
  python scripts/create/gate_private_decision_victim.py \
    --model "${MODEL}" --victim-adapter "${VICTIM}" --records "${d}/task_eval.json" \
    --min-victim-acc 0.98 --max-base-victim-agree 1.0 \
    --out-json "${VICTIM}/gate_endpoint_$(basename "${d}").json"
done
echo "READY"
