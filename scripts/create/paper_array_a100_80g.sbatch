#!/bin/bash -l
# 70B rematch on A100-80G only (avoid Blackwell sm_120 nodes).
#SBATCH --job-name=ls-fix-scale70
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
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
module load cuda 2>/dev/null || true
cd "${REPO}"
CONFIG="$(printf '%s/run-%04d.yaml' "${CONFIG_DIR}" "${SLURM_ARRAY_TASK_ID}")"
[[ -f "${CONFIG}" ]] || { echo "Missing ${CONFIG}" >&2; exit 1; }
echo "=== $(date -Is) host=${HOSTNAME} task=${SLURM_ARRAY_TASK_ID} ==="
nvidia-smi -L || true
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m lorasteer.cli run --config "${CONFIG}" --output-root "${OUTPUT_ROOT}" --verbose
echo "=== $(date -Is) done ==="
