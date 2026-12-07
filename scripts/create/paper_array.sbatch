#!/bin/bash -l
#SBATCH --job-name=lorasteer
#SBATCH --account=default  # set to your site account before submit
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=48:00:00
# Logs on project Ceph volume (NOT $HOME / login node).
#SBATCH --output=${CREATE_BASE}/%u/lorasteer_ndss/logs/%A_%a.out
#SBATCH --error=${CREATE_BASE}/%u/lorasteer_ndss/logs/%A_%a.err
#
# One array task = one expanded config. Resumable / skip-if-DONE.
# Submit via scripts/create/submit_array.sh (sets --array and env).
# Fallback: --partition=gpu if nmes_gpu is full.

set -euo pipefail

# Slurm copies this file to slurmd/job*/slurm_script, so BASH_SOURCE cannot
# locate sibling paths.sh. Resolve CREATE_BASE from submit-time env first.
if [[ -z "${CREATE_BASE:-}" ]]; then
  export CREATE_BASE="${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss"
fi
if [[ -f "${CREATE_BASE}/repo/scripts/create/paths.sh" ]]; then
  # shellcheck disable=SC1091
  source "${CREATE_BASE}/repo/scripts/create/paths.sh"
fi
BASE="${CREATE_BASE}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BASE}/outputs_hf}"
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
CONFIG="$(printf "%s/run-%04d.yaml" "${CONFIG_DIR}" "${SLURM_ARRAY_TASK_ID}")"
if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config: ${CONFIG}" >&2
  exit 1
fi

echo "=== $(date -Is) host=${HOSTNAME} task=${SLURM_ARRAY_TASK_ID} CREATE_BASE=${BASE} ==="
nvidia-smi -L || true
python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("CUDA not available")
n = torch.cuda.device_count()
print(f"cuda.device_count={n}", flush=True)
if n < 2:
    sys.exit(f"need >=2 GPUs, got {n}")
for i in range(2):
    tot = torch.cuda.get_device_properties(i).total_memory / 1024**3
    print(f"cuda:{i} {torch.cuda.get_device_name(i)} {tot:.1f} GiB", flush=True)
    if tot < 30:
        sys.exit(f"GPU {i} is {tot:.1f} GiB (likely MIG); refusing")
print("GPU_GUARD_OK", flush=True)
PY
python -m lorasteer.cli run --config "${CONFIG}" --output-root "${OUTPUT_ROOT}"
echo "=== $(date -Is) done task=${SLURM_ARRAY_TASK_ID} ==="
