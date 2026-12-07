#!/usr/bin/env bash
# Expand one or more suite YAMLs into OUTPUT_ROOT and submit a Slurm array.
set -euo pipefail

BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${1:?usage: expand_and_submit_suites.sh OUTPUT_ROOT suite1.yaml [suite2.yaml...]}"
shift
MAX_PARALLEL="${MAX_PARALLEL:-4}"
PARTITION="${PARTITION:-nmes_gpu}"
CONSTRAINT="${CONSTRAINT:-a100_40g}"
TIME_LIMIT="${TIME_LIMIT:-48:00:00}"
EXTRA_SBATCH="${EXTRA_SBATCH:-}"

# shellcheck disable=SC1091
source "${BASE}/env.sh"
cd "${REPO}"

mkdir -p "${OUTPUT_ROOT}/expanded_configs" "${BASE}/logs"

export EXPAND_OUTPUT_ROOT="${OUTPUT_ROOT}"
export EXPAND_REPO="${REPO}"
python - "$@" <<'PY'
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from lorasteer.config import save_yaml
from lorasteer.experiments.suite import expand_suite

repo = Path(os.environ["EXPAND_REPO"])
out = Path(os.environ["EXPAND_OUTPUT_ROOT"])
expanded = out / "expanded_configs"
expanded.mkdir(parents=True, exist_ok=True)
for p in expanded.glob("run-*.yaml"):
    p.unlink()

manifest = []
index = 0
for suite_rel in sys.argv[1:]:
    suite_path = Path(suite_rel)
    if not suite_path.is_absolute():
        cand = repo / suite_rel
        if cand.exists():
            suite_path = cand
        else:
            suite_path = repo / "configs" / "suites" / Path(suite_rel).name
    configs = expand_suite(suite_path)
    for config in configs:
        path = expanded / f"run-{index:04d}.yaml"
        save_yaml(config, path)
        try:
            suite_show = str(suite_path.relative_to(repo))
        except ValueError:
            suite_show = str(suite_path)
        manifest.append(
            {
                "index": index,
                "suite": suite_show,
                "name": config.get("name"),
                "seed": config.get("seed"),
                "config": str(path),
            }
        )
        index += 1

(out / "array_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Wrote {index} configs under {expanded}")
if index == 0:
    raise SystemExit("no configs expanded")
print(f"SLURM_ARRAY_TASK_ID range: 0-{index - 1}")
for m in manifest:
    print(f"  {m['index']:04d} {m['name']} seed={m['seed']}")
PY

N="$(python3 -c "import json; print(len(json.load(open('${OUTPUT_ROOT}/array_manifest.json'))))")"
LAST=$((N - 1))
echo "Submitting array 0-${LAST}%${MAX_PARALLEL} → ${OUTPUT_ROOT} partition=${PARTITION}"

SBATCH_ARGS=(
  --job-name="${JOB_NAME:-ls-rematch}"
  --partition="${PARTITION}"
  --time="${TIME_LIMIT}"
  --export=ALL,CREATE_BASE="${BASE}",OUTPUT_ROOT="${OUTPUT_ROOT}",CONFIG_DIR="${OUTPUT_ROOT}/expanded_configs"
  --array="0-${LAST}%${MAX_PARALLEL}"
)
if [[ -n "${CONSTRAINT}" ]]; then
  SBATCH_ARGS+=(--constraint="${CONSTRAINT}")
fi

if [[ "${SUBMIT:-1}" == "0" ]]; then
  echo "Expanded only (SUBMIT=0); not submitting."
  exit 0
fi

# shellcheck disable=SC2086
sbatch "${SBATCH_ARGS[@]}" ${EXTRA_SBATCH} "${REPO}/scripts/create/paper_array.sbatch"
