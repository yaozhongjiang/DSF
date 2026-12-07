#!/usr/bin/env bash
# Endpoint holdouts of the numeric-score control (reviewer M3): hide score 0.10 or 0.90.
#
# Proposition 3 (approve iff score <= tau, tau in {0.25,...,0.75}) predicts both
# values are identified on this asset: every cell approves at 0.20, so monotonicity
# forces approve at 0.10; every cell rejects at 0.80, so it forces reject at 0.90.
# The held-out sets are therefore single-class (108 approve / 108 reject), BA is
# undefined, and the pre-registered reading uses agreement:
#   * prediction confirmed if three-seed mean agreement >= 0.95 (the neighbour
#     baseline scores 1.0);
#   * reference: order-blind substitution, the mean agreement of substituting each
#     seen score, = 0.4375 for both values.
# Fixed here before the runs. Analysis: scripts/analyze_numeric_endpoint.py.
#
# Run on the login node from the repo root (account from $SBATCH_ACCOUNT):
#   bash scripts/create/submit_numeric_endpoint.sh
set -euo pipefail
USR="${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="${USR}/lorasteer_tmp"
cd "${REPO}"
mkdir -p logs
ROOT=artifacts/tasks/decision_numeric_endpoint
SUITE=configs/suites/sp27_numeric_endpoint_hf.yaml
NAME=sp27_numeric_endpoint
OUT="${USR}/lorasteer_out/${NAME}"
CONC="${CONC:-3}"

echo "=== prepare endpoint LOFO splits (victim task untouched) ==="
python scripts/prepare_numeric_decision_task.py --skip-victim-task \
  --lofo-root "${ROOT}" --specs score:0.10 score:0.90 > /dev/null
python - <<'PY'
import json
for s in json.load(open("artifacts/tasks/decision_numeric_endpoint/index.json")):
    sub = [v["agr"] for k, v in s["baselines_cd"].items() if k.startswith("sub:")]
    print(s["spec"], "cd", s["n_eval"]["cd"], s["cd_labels"], "nn agr", s["baselines_cd"]["nn"]["agr"],
          "order-blind agr", round(sum(sub) / len(sub), 4))
PY
python scripts/emit_numeric_lofo_suite.py --output "${SUITE}" --lofo-root "${ROOT}" --specs score:0.10 score:0.90
sed -i 's/^name: sp27_numeric_lofo_hf/name: sp27_numeric_endpoint_hf/' "${SUITE}"

echo "=== submit victim gate ==="
GATE_JOB=$(sbatch --parsable scripts/create/gate_numeric_endpoint.sbatch)
echo "GATE_JOB=${GATE_JOB}"

rm -rf "${OUT}/runs" "${OUT}/expanded_configs" 2>/dev/null || true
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
ATTACK_JOB=$(sbatch --parsable --dependency="afterok:${GATE_JOB}" --job-name="${NAME}" \
  --array="0-$((N - 1))%${CONC}" --export=ALL,MODE=run,OUT="${OUT}" \
  "${REPO}/scripts/create/decision_diag.sbatch")
echo "ATTACK_JOB=${ATTACK_JOB} N=${N} (out ${OUT})"
echo "afterwards: python scripts/analyze_numeric_endpoint.py --runs \"${OUT}/runs/*\" --out results/numeric_endpoint.json"
squeue -u "${USER}" -o "%.18i %.12P %.28j %.8T %.10M %R" | head -20
