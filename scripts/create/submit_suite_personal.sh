#!/bin/bash
# Expand a suite into personal scratch and submit it as one Slurm array that runs
# scripts/create/decision_diag.sbatch (MODE=run). Usage:
#   submit_suite_personal.sh <suite.yaml> <out-name> [max-concurrent]
set -euo pipefail
SUITE="$1"
NAME="$2"
CONC="${3:-4}"
USR="${LORASTEER_USER_SCRATCH:-/scratch/users/$USER}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
OUT="${USR}/lorasteer_out/${NAME}"

# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="${USR}/lorasteer_tmp"
cd "${REPO}"
mkdir -p "${OUT}/expanded_configs"
N=$(python - "${SUITE}" "${OUT}" <<'PY'
import json, sys
from pathlib import Path
from lorasteer.config import save_yaml
from lorasteer.experiments.suite import expand_suite
suite, out = sys.argv[1], Path(sys.argv[2])
configs = expand_suite(suite)
manifest = []
for i, c in enumerate(configs):
    save_yaml(c, out / "expanded_configs" / f"run-{i:04d}.yaml")
    manifest.append({"index": i, "name": c["name"], "seed": c["seed"], "budget": c["attack"]["total_budget"]})
(out / "array_manifest.json").write_text(json.dumps(manifest, indent=2))
print(len(configs))
PY
)
JOB=$(sbatch --parsable --job-name="${NAME}" --array=0-$((N - 1))%"${CONC}" \
  --export=ALL,MODE=run,OUT="${OUT}" "${REPO}/scripts/create/decision_diag.sbatch")
echo "${NAME}: ${N} runs -> array ${JOB} (out ${OUT})"
