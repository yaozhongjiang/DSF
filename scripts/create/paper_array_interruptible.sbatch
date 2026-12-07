#!/bin/bash -l
# Array runner for interruptible_gpu (no a100_40g constraint).
#SBATCH --job-name=ls-rematch-scale70
#SBATCH --partition=interruptible_gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/%A_%a.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/%A_%a.err

set -euo pipefail

BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BASE}/outputs_hf_rematch_scale70}"
CONFIG_DIR="${CONFIG_DIR:-${OUTPUT_ROOT}/expanded_configs}"

# shellcheck disable=SC1091
source "${BASE}/env.sh"
TOKEN_FILE="${BASE}/secrets/hf_token"
if [[ -f "${TOKEN_FILE}" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(tr -d ' \n\r' < "${TOKEN_FILE}")"
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi
if type module >/dev/null 2>&1; then
  module load cuda 2>/dev/null || true
fi

cd "${REPO}"
CONFIG="$(printf '%s/run-%04d.yaml' "${CONFIG_DIR}" "${SLURM_ARRAY_TASK_ID}")"
if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config: ${CONFIG}" >&2
  exit 1
fi

echo "=== $(date -Is) host=${HOSTNAME} task=${SLURM_ARRAY_TASK_ID} ==="
nvidia-smi -L || true
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

python -m lorasteer.cli run --config "${CONFIG}" --output-root "${OUTPUT_ROOT}" --verbose
echo "=== $(date -Is) done task=${SLURM_ARRAY_TASK_ID} ==="
