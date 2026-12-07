#!/usr/bin/env bash
# Resubmit only failed array tasks (and optionally NaN lorasteer runs after cleanup).
set -euo pipefail

PARENT_JOB="${1:-35988328}"
BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
OUTPUT_ROOT="${2:-${BASE}/outputs_hf}"
INCLUDE_NAN="${INCLUDE_NAN:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"

cd "${BASE}/repo"
TASK_FILE="${OUTPUT_ROOT}/failed_task_ids.txt"
NAN_FLAG=()
if [[ "${INCLUDE_NAN}" == "1" ]]; then
  NAN_FLAG=(--include-nan-lorasteer)
  echo "Cleaning NaN completion markers before rerun..."
  python scripts/create/cleanup_bad_runs.py --output-root "${OUTPUT_ROOT}"
fi

python scripts/create/list_failed_tasks.py \
  --job "${PARENT_JOB}" \
  --output-root "${OUTPUT_ROOT}" \
  --output "${TASK_FILE}" \
  "${NAN_FLAG[@]}"

COUNT="$(python - <<PY
line=open("${TASK_FILE}").read().strip()
print(0 if not line else len(line.split(",")))
PY
)"
if [[ "${COUNT}" -eq 0 ]]; then
  echo "No failed tasks to resubmit."
  exit 0
fi

ARRAY_SPEC="$(tr '\n' ',' < "${TASK_FILE}" | sed 's/,$//')%${MAX_PARALLEL}"
echo "Resubmitting ${COUNT} tasks: ${ARRAY_SPEC}"
sbatch \
  --export=ALL,CREATE_BASE="${BASE}",OUTPUT_ROOT="${OUTPUT_ROOT}",CONFIG_DIR="${OUTPUT_ROOT}/expanded_configs" \
  --array="${ARRAY_SPEC}" \
  scripts/create/paper_array.sbatch
