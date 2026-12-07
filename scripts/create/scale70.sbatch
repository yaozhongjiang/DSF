#!/bin/bash -l
# Resume Llama-2-70B scale run (interruptible; may be preempted again).
#SBATCH --job-name=ls-scale70
#SBATCH --partition=interruptible_gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/scale70_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/scale70_%j.err
#
# Resumes from outputs_hf/scale-llama2-70b-s42-*/checkpoints via the same
# config.resolved.yaml (must not change fields that affect config_hash).

set -euo pipefail

BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
REPO="${BASE}/repo"
OUT="${BASE}/outputs_hf"
# Prefer the in-progress run's frozen config so hash/resume match.
CONFIG="${SCALE70_CONFIG:-${OUT}/scale-llama2-70b-s42-d39ecf7ea0a2/config.resolved.yaml}"

# shellcheck disable=SC1091
source "${BASE}/env.sh"
# Prefetched weights live under hub/; avoid a second transformers/ tree.
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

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
if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config: ${CONFIG}" >&2
  exit 1
fi

echo "=== $(date -Is) host=${HOSTNAME} resume scale70 ==="
echo "CONFIG=${CONFIG}"
nvidia-smi -L || true
free -h | head -2
python -c 'import torch; print("cuda", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'

python -m lorasteer.cli run --config "${CONFIG}" --output-root "${OUT}" --verbose
echo "=== $(date -Is) done scale70 ==="
