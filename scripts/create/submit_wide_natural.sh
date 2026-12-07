#!/usr/bin/env bash
# Wide decision asset, natural coverage (reviewer M1/M2): prepare data, train + gate the
# victim, then run the 10-run attack suite only if the gates pass (afterok).
# Run on the login node from the repo root:  bash scripts/create/submit_wide_natural.sh
# Set SKIP_VICTIM=1 to reuse a gated victim and submit only the attacks (ALLOW_UNGATED=1 also
# accepts a trained victim with a relaxed gate; SKIP_PREPARE=1 keeps the existing task data).
# VARIANT=exceptions runs the contrast asset (private exception cells, 6 runs); add PROXY=p16
# for the rank-16 all-linear proxy (separate suite and output directory).
set -euo pipefail
USR="${LORASTEER_USER_SCRATCH:-/scratch/users/k2693154}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="${USR}/lorasteer_tmp"
cd "${REPO}"
VARIANT="${VARIANT:-class}"
if [[ "${VARIANT}" == "exceptions" ]]; then
  NAME=sp27_wide_exc; SUITE=sp27_wide_exc_hf; SFX=_exc
  if [[ "${PROXY:-r8}" == "p16" ]]; then NAME=sp27_wide_exc_p16; SUITE=sp27_wide_exc_p16_hf; fi
else
  NAME=sp27_wide_natural; SUITE=sp27_wide_natural_hf; SFX=""
fi
VTAG=""; VMODEL="NousResearch/Llama-2-7b-hf"
if [[ "${BASE:-llama2}" == "qwen25" ]]; then
  [[ "${VARIANT}" == "class" ]] || { echo "BASE=qwen25 is defined for the class variant"; exit 1; }
  NAME=sp27_wide_natural_qwen25; SUITE=sp27_wide_natural_qwen25_hf; VTAG=_qwen25; VMODEL="Qwen/Qwen2.5-7B"
fi
NATDIR="artifacts/tasks/decision_wide${SFX}_natural"
OUT="${USR}/lorasteer_out/${NAME}"
CONC="${CONC:-3}"
PARTITIONS="${PARTITIONS:-nmes_gpu,gpu,interruptible_gpu}"
EXCLUDE="${EXCLUDE:-arc-hpc-comp054,arc-hpc-comp040}"

if [[ -z "${SKIP_PREPARE:-}" ]]; then
echo "=== prepare wide asset ==="
python scripts/prepare_wide_decision_task.py --variant "${VARIANT}" --exc-per-cell "${EXC_PER_CELL:-4}" > "${TMPDIR}/wide_prepare${SFX}.json"
python - "${NATDIR}/index.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
for s in r:
    print(s["name"], "queried cells", s["queried_cells"], "uncovered", s["uncovered_cell_share"], s["eval_split"],
          s.get("exception_cases_by_split", ""))
PY
fi
python scripts/emit_wide_natural_suite.py --variant "${VARIANT}" --proxy "${PROXY:-r8}" --base "${BASE:-llama2}"

DEP=()
if [[ -z "${SKIP_VICTIM:-}" ]]; then
  echo "=== submit victim training + gates ==="
  TRAIN_JOB=$(sbatch --parsable --partition="${PARTITIONS}" --exclude="${EXCLUDE}" \
    --job-name="dec_wide${SFX}${VTAG}_victim" \
    --export=ALL,VARIANT="${VARIANT}",VICTIM_TAG="${VTAG}",VICTIM_MODEL="${VMODEL}" \
    scripts/create/train_decision_wide.sbatch)
  echo "TRAIN_JOB=${TRAIN_JOB}"
  DEP=(--dependency="afterok:${TRAIN_JOB}")
else
  # ALLOW_UNGATED=1: use a trained victim whose gate was relaxed (recorded in the suite header).
  [[ -f "artifacts/victims/decision_wide${SFX}${VTAG}/gate_shared_eval.json" || \
     ( -n "${ALLOW_UNGATED:-}" && -f "artifacts/victims/decision_wide${SFX}${VTAG}/TRAINING_DONE" ) ]] \
    || { echo "no gated victim"; exit 1; }
fi

rm -rf "${OUT}/runs" "${OUT}/expanded_configs" 2>/dev/null || true
mkdir -p "${OUT}/expanded_configs"
N=$(python - "configs/suites/${SUITE}.yaml" "${OUT}" "decision_wide${SFX}" "${VTAG}" "${VMODEL}" <<'PY'
import json, sys
from pathlib import Path
from lorasteer.config import save_yaml
from lorasteer.experiments.suite import expand_suite
suite, out, task, vtag, vmodel = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
victim = task + vtag
configs = expand_suite(suite)
manifest = []
for i, c in enumerate(configs):
    assert c["attack"]["query_selection"] == "sequential" and c["attack"]["total_budget"] == 2000
    assert c["model"]["victim"]["adapter_path"].endswith(victim), c["model"]["victim"]
    assert c["model"]["victim"]["model_name_or_path"] == vmodel == c["model"]["proxy"]["model_name_or_path"], c["model"]
    assert f"/{task}_natural/" in c["data"]["train_prompts"], c["data"]["train_prompts"]
    assert f"/{task}_natural/" in c["task_evaluation"]["records"], c["task_evaluation"]["records"]
    save_yaml(c, out / "expanded_configs" / f"run-{i:04d}.yaml")
    manifest.append({"index": i, "name": c["name"], "seed": c["seed"],
                     "train_prompts": c["data"]["train_prompts"]})
(out / "array_manifest.json").write_text(json.dumps(manifest, indent=2))
print(len(configs))
PY
)
echo "expanded ${N} runs"
ATTACK_JOB=$(sbatch --parsable "${DEP[@]}" --job-name="${NAME}" \
  --partition="${PARTITIONS}" --constraint=a100_40g --exclude="${EXCLUDE}" --time=02:00:00 \
  --array="0-$((N - 1))%${CONC}" --export=ALL,MODE=run,OUT="${OUT}" \
  "${REPO}/scripts/create/decision_diag.sbatch")
echo "ATTACK_JOB=${ATTACK_JOB} N=${N} (out ${OUT})"
echo "afterwards: python scripts/analyze_wide_natural.py --variant ${VARIANT} --runs '${OUT}/runs/*' --out results/wide${SFX:-_natural}${VTAG}.json"
squeue -u "${USER}" -o "%.18i %.12P %.28j %.8T %.10M %R" | head -20
