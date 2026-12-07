#!/usr/bin/env bash
# Expand a suite into OUT and submit on departmental A100-40G (7B FP16 fits).
# GPU partitions only allow account=kcl; a100_80g + interruptible_gpu stalls for weeks.
set -euo pipefail
BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
REPO="${BASE}/repo"
OUT="${1:?usage: submit_suite_a10080.sh OUT suite.yaml [job_name]}"
SUITE="${2:?}"
JOB_NAME="${3:-ls-suite}"
TIME_LIMIT="${TIME_LIMIT:-18:00:00}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
ACCOUNT="${ACCOUNT:-kcl}"
PARTITION="${PARTITION:-nmes_gpu}"
CONSTRAINT="${CONSTRAINT:-a100_40g}"
source "${BASE}/env.sh"
export CREATE_BASE="$BASE"
mkdir -p "$OUT" "$BASE/logs"
JOB_NAME="$JOB_NAME" MAX_PARALLEL="$MAX_PARALLEL" PARTITION="$PARTITION" CONSTRAINT="$CONSTRAINT" TIME_LIMIT="$TIME_LIMIT" \
  SUBMIT=0 \
  bash "$REPO/scripts/create/expand_and_submit_suites.sh" "$OUT" "$SUITE"
N="$(python3 -c "import json; print(len(json.load(open('${OUT}/array_manifest.json'))))")"
LAST=$((N - 1))
SB="$BASE/tmp/${JOB_NAME}.sbatch"
cat > "$SB" <<SBATCH
#!/bin/bash -l
#SBATCH --job-name=${JOB_NAME}
#SBATCH --account=${ACCOUNT}
#SBATCH --partition=${PARTITION}
#SBATCH --constraint=${CONSTRAINT}
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=${TIME_LIMIT}
#SBATCH --requeue
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/%A_%a.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/%A_%a.err
set -euo pipefail
BASE="\${CREATE_BASE:-/scratch/prj/inf_du/\${USER}/lorasteer_ndss}"
REPO="\${BASE}/repo"
OUTPUT_ROOT="\${OUTPUT_ROOT}"
CONFIG_DIR="\${CONFIG_DIR:-\${OUTPUT_ROOT}/expanded_configs}"
source "\${BASE}/env.sh"
TOKEN_FILE="\${BASE}/secrets/hf_token"
if [[ -f "\${TOKEN_FILE}" ]]; then
  export HF_TOKEN
  HF_TOKEN="\$(tr -d ' \\n\\r' < "\${TOKEN_FILE}")"
  export HUGGING_FACE_HUB_TOKEN="\${HF_TOKEN}"
fi
module load cuda 2>/dev/null || true
cd "\${REPO}"
CONFIG="\$(printf '%s/run-%04d.yaml' "\${CONFIG_DIR}" "\${SLURM_ARRAY_TASK_ID}")"
[[ -f "\${CONFIG}" ]] || { echo "Missing \${CONFIG}" >&2; exit 1; }
export TRANSFORMERS_CACHE="\${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="\${HF_HOME}/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
echo "=== \$(date -Is) host=\${HOSTNAME} task=\${SLURM_ARRAY_TASK_ID} job=${JOB_NAME} ==="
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
python -m lorasteer.cli run --config "\${CONFIG}" --output-root "\${OUTPUT_ROOT}"
echo "=== \$(date -Is) done ==="
SBATCH
sbatch --account="${ACCOUNT}" --partition="${PARTITION}" --constraint="${CONSTRAINT}" \
  --array="0-${LAST}%${MAX_PARALLEL}" \
  --export=ALL,CREATE_BASE="${BASE}",OUTPUT_ROOT="${OUT}",CONFIG_DIR="${OUT}/expanded_configs" \
  "$SB"
echo "Submitted ${JOB_NAME} array 0-${LAST} partition=${PARTITION} account=${ACCOUNT} constraint=${CONSTRAINT} → ${OUT}"
