#!/usr/bin/env bash
# Submit / resubmit the paper Slurm array (max 4 concurrent 2-GPU jobs = 8 GPUs).
# Storage: project Ceph via paths.sh (never $HOME / login-node disk).
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.sh"
BASE="${CREATE_BASE}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${1:-${BASE}/outputs_hf}"
CONFIG_DIR="${OUTPUT_ROOT}/expanded_configs"
MANIFEST="${OUTPUT_ROOT}/array_manifest.json"
MAX_PARALLEL="${MAX_PARALLEL:-4}"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "Missing ${MANIFEST}; run expand_all.sh first." >&2
  exit 1
fi

N="$(python3 -c "import json; print(len(json.load(open('${MANIFEST}'))))")"
LAST=$((N - 1))
mkdir -p "${BASE}/logs"

echo "Submitting array 0-${LAST}%${MAX_PARALLEL} → ${OUTPUT_ROOT} (CREATE_BASE=${BASE})"
sbatch \
  --export=ALL,CREATE_BASE="${BASE}",OUTPUT_ROOT="${OUTPUT_ROOT}",CONFIG_DIR="${CONFIG_DIR}" \
  --array="0-${LAST}%${MAX_PARALLEL}" \
  "${REPO}/scripts/create/paper_array.sbatch"
