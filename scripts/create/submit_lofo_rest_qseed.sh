#!/usr/bin/env bash
# Reviewer N3: rerun the eight non-region LOFO values (seller, category, risk) with the
# query seed tied to the run seed, as the region splits already were. 24 runs, each
# ~15-25 min on one A100 40G. No victim gate: the decision victim and the LOFO splits
# are the ones used by the pre-registered round (victim accuracy 1.0 on every split).
#
# Run on the login node from the repo root (account from $SBATCH_ACCOUNT):
#   bash scripts/create/submit_lofo_rest_qseed.sh
# Node exclusions: comp054 exposes 5 GB MIG slices under a100_40g (OOM on Llama-2-7B);
# comp040 failed with "CUDA error: invalid program counter". Override with EXCLUDE=...
set -euo pipefail
USR="${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="${USR}/lorasteer_tmp"
cd "${REPO}"
mkdir -p logs
SUITE=configs/suites/sp27_cd_b3_lofo_rest_qseed_hf.yaml
NAME=sp27_cd_b3_lofo_rest_qseed
OUT="${USR}/lorasteer_out/${NAME}"
CONC="${CONC:-3}"
PARTITIONS="${PARTITIONS:-nmes_gpu,gpu,interruptible_gpu}"
EXCLUDE="${EXCLUDE:-arc-hpc-comp054,arc-hpc-comp040}"

echo "=== check splits ==="
for v in seller_verified seller_unverified category_electronics category_grocery \
         category_restricted risk_none risk_elevated risk_high; do
  d="artifacts/tasks/decision_lofo/lofo_${v}"
  for f in attack_train_prompts.json token_eval_prompts.json task_eval.json; do
    [[ -f "${d}/${f}" ]] || { echo "missing ${d}/${f}"; exit 1; }
  done
done
[[ -f artifacts/victims/decision/adapter_config.json ]] || { echo "missing decision victim"; exit 1; }

echo "=== emit and expand suite ==="
python scripts/emit_lofo_qseed_suite.py --output "${SUITE}"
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
    assert c["attack"]["query_seed"] == c["seed"], (c["name"], c["seed"])
    save_yaml(c, out / "expanded_configs" / f"run-{i:04d}.yaml")
    manifest.append({"index": i, "name": c["name"], "seed": c["seed"],
                     "query_seed": c["attack"]["query_seed"], "budget": c["attack"]["total_budget"]})
(out / "array_manifest.json").write_text(json.dumps(manifest, indent=2))
print(len(configs))
PY
)
echo "expanded ${N} runs"

ATTACK_JOB=$(sbatch --parsable --job-name="${NAME}" \
  --partition="${PARTITIONS}" --constraint=a100_40g --exclude="${EXCLUDE}" --time=01:00:00 \
  --array="0-$((N - 1))%${CONC}" --export=ALL,MODE=run,OUT="${OUT}" \
  "${REPO}/scripts/create/decision_diag.sbatch")
echo "ATTACK_JOB=${ATTACK_JOB} N=${N} (out ${OUT})"
cat <<EOF
afterwards (repo root, PYTHONPATH=src, LORASTEER_SCRATCH=${USR}/lorasteer_out):
  python scripts/verify_lofo_substitution.py --groups llama_rest_qseed --out results/lofo_rest_qseed_substitution.json
  python scripts/rule_free_audit.py analyze --cache results/rule_free/llama_decision.json \\
      --groups llama_rest_qseed --out results/rule_free/audit_llama_rest_qseed.json
EOF
squeue -u "${USER}" -o "%.18i %.12P %.28j %.8T %.10M %R" | head -20
