#!/usr/bin/env bash
# Code Ocean entry point (Reproducible Run), called by ./run (do not rename to run.sh). CPU only, under a minute.
# Reproduces the parts of the paper that need no GPU or model weights:
#   1. unit and regression tests (incl. answer-position indexing),
#   2. the coverage-gap simulation (Table S-coverage),
#   3. the structured-learner attackers on the CD, LOFO and numeric splits (Section S-structured),
#   4. the wide decision asset and its natural-coverage splits (Section S-wide: uncovered shares),
#   5. the toy CPU smoke suite of the attack pipeline.
# LLM victim training and attacks need a CUDA GPU and Hugging Face weights; see REPRODUCE.md.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${RESULTS:-}" ]]; then :; elif [[ -d /results && -w /results ]]; then RESULTS=/results
else RESULTS="${CODE}/results_run"; fi
WORK="$(mktemp -d)"
mkdir -p "${RESULTS}"
cd "${CODE}"
export PYTHONPATH="${CODE}/src" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
PY="${PYTHON:-python3}"
log() { echo "=== $(date -u +%H:%M:%S) $*"; }

log "environment"
if ! "${PY}" -c "import numpy, scipy, pandas, yaml, tqdm, sklearn, matplotlib, pytest, torch" 2>/dev/null; then
  log "installing missing Python packages (CPU; needs internet, see requirements-cpu.txt)"
  "${PY}" -c "import torch" 2>/dev/null || "${PY}" -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
  "${PY}" -m pip install --quiet numpy scipy pandas pyyaml tqdm scikit-learn matplotlib pytest
fi
"${PY}" -c "import sys, numpy, sklearn, torch, pandas; print(sys.version.split()[0], 'torch', torch.__version__, 'sklearn', sklearn.__version__)" | tee "${RESULTS}/environment.txt"

log "1/5 tests"
"${PY}" -m pytest -q -p no:cacheprovider tests 2>&1 | tee "${RESULTS}/tests.txt"

log "2/5 coverage-gap simulation"
"${PY}" scripts/coverage_gap_simulation.py --out-json "${RESULTS}/coverage_gap.json" | tee "${RESULTS}/coverage_gap.txt"

log "3/5 structured-learner attackers"
"${PY}" scripts/prepare_decision_lofo_split.py --output-root "${WORK}/decision_lofo" > /dev/null
"${PY}" scripts/prepare_numeric_decision_task.py --task-root "${WORK}" \
  --lofo-root "${WORK}/decision_numeric_lofo" --skip-victim-task > /dev/null
"${PY}" scripts/structured_learner_baselines.py --cd-dir artifacts/tasks/decision_cd \
  --lofo-root "${WORK}/decision_lofo" --numeric-lofo-root "${WORK}/decision_numeric_lofo" \
  --out-json "${RESULTS}/structured_learners.json" | tee "${RESULTS}/structured_learners.txt"

log "4/5 wide decision asset"
"${PY}" scripts/prepare_wide_decision_task.py --task-root "${WORK}" \
  --nat-root "${WORK}/decision_wide_natural" > "${RESULTS}/wide_prepare.json"
cp "${WORK}/decision_wide_natural/index.json" "${RESULTS}/wide_natural_index.json"

log "5/5 CPU smoke suite"
"${PY}" -m lorasteer.cli suite --suite configs/suites/smoke_toy.yaml \
  --output-root "${WORK}/outputs_smoke" --keep-going 2>&1 | tail -20 | tee "${RESULTS}/smoke.txt"
mkdir -p "${RESULTS}/smoke_runs"
for m in "${WORK}"/outputs_smoke/*/metrics.json; do [[ -f "$m" ]] && cp "$m" "${RESULTS}/smoke_runs/$(basename "$(dirname "$m")").json"; done

cp results/*.json "${RESULTS}/" 2>/dev/null || true   # GPU-run summaries reported in the paper
rm -rf "${WORK}"
log "done; outputs in ${RESULTS}"
