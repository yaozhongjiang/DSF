#!/usr/bin/env bash
set -euo pipefail
BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${1:-${BASE}/outputs_hf}"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
cd "${REPO}"
python scripts/create/expand_all.py --repo-root "${REPO}" --output-root "${OUTPUT_ROOT}"
