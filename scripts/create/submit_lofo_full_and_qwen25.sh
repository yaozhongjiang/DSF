#!/usr/bin/env bash
# Prepare full LOFO artifacts, submit LOFO suite, train Qwen2.5 victim, then CD/ID suite.
set -euo pipefail
USR=/scratch/users/k2693154
REPO="${USR}/lorasteer_ndss_repo"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="${USR}/lorasteer_tmp"
cd "${REPO}"

echo "=== prepare LOFO all-levels ==="
python scripts/prepare_decision_lofo_split.py --all-levels --output-root artifacts/tasks/decision_lofo
echo "lofo dirs: $(ls artifacts/tasks/decision_lofo | wc -l)"

echo "=== submit full LOFO suite ==="
bash scripts/create/submit_suite_personal.sh configs/suites/sp27_cd_b3_lofo_full_hf.yaml sp27_cd_b3_lofo_full 3

echo "=== submit Qwen2.5 decision victim training ==="
TRAIN_JOB=$(sbatch --parsable scripts/create/train_decision_qwen25.sbatch)
echo "TRAIN_JOB=${TRAIN_JOB}"

echo "=== expand + submit Qwen2.5 CD/ID suite (afterok:${TRAIN_JOB}) ==="
NAME=sp27_qwen25_decision_cd_id
OUT="${USR}/lorasteer_out/${NAME}"
CONC=3
mkdir -p "${OUT}/expanded_configs"
N=$(python - configs/suites/sp27_qwen25_decision_cd_id_hf.yaml "${OUT}" <<'PY'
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
QWEN_JOB=$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" --job-name="${NAME}" \
  --array="0-$((N - 1))%${CONC}" \
  --export=ALL,MODE=run,OUT="${OUT}" \
  "${REPO}/scripts/create/decision_diag.sbatch")
echo "QWEN_JOB=${QWEN_JOB} N=${N}"
squeue -u "${USER}" -o "%.18i %.12P %.28j %.8T %.10M %R" | head -30
