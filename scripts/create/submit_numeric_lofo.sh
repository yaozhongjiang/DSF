#!/usr/bin/env bash
# Numeric-score LOFO control: prepare data, train + gate the victim, then run the
# 9-run attack suite only if the gates pass (afterok). Run on the login node from
# the repo root:  bash scripts/create/submit_numeric_lofo.sh
# Afterwards:     python scripts/analyze_numeric_lofo.py --runs "${USR}/lorasteer_out/sp27_numeric_lofo/runs/*"
set -euo pipefail
USR="${LORASTEER_USER_SCRATCH:-/scratch/users/k2693154}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="${USR}/lorasteer_tmp"
cd "${REPO}"

echo "=== prepare numeric task + LOFO splits ==="
python scripts/prepare_numeric_decision_task.py \
  --task-root artifacts/tasks --lofo-root artifacts/tasks/decision_numeric_lofo > /dev/null
python - <<'PY'
import json
for s in json.load(open("artifacts/tasks/decision_numeric_lofo/index.json")):
    print(s["spec"], "cd", s["n_eval"]["cd"], s["cd_labels"], "nbr-agree", s["neighbour_agreement"])
PY
python scripts/emit_numeric_lofo_suite.py

# Drop any prior attack array that was left DependencyNeverSatisfied after a gate fail.
if [[ -n "${CANCEL_OLD:-1}" ]]; then
  echo "=== cancel stale numeric jobs (if any) ==="
  scancel -n sp27_numeric_lofo -u "${USER}" 2>/dev/null || true
  scancel -n dec_numeric_victim -u "${USER}" 2>/dev/null || true
fi

echo "=== submit victim training + gates ==="
TRAIN_JOB=$(sbatch --parsable scripts/create/train_decision_numeric.sbatch)
echo "TRAIN_JOB=${TRAIN_JOB}"

NAME=sp27_numeric_lofo
OUT="${USR}/lorasteer_out/${NAME}"
CONC="${CONC:-3}"
# Fresh attack out-dir so a failed prior array cannot mix DONE markers.
rm -rf "${OUT}/runs" "${OUT}/expanded_configs" 2>/dev/null || true
mkdir -p "${OUT}/expanded_configs"
N=$(python - configs/suites/sp27_numeric_lofo_hf.yaml "${OUT}" <<'PY'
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
ATTACK_JOB=$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" --job-name="${NAME}" \
  --array="0-$((N - 1))%${CONC}" \
  --export=ALL,MODE=run,OUT="${OUT}" \
  "${REPO}/scripts/create/decision_diag.sbatch")
echo "ATTACK_JOB=${ATTACK_JOB} N=${N} (out ${OUT})"
squeue -u "${USER}" -o "%.18i %.12P %.28j %.8T %.10M %R" | head -20
