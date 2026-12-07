#!/usr/bin/env bash
# Resubmit FAILED tasks from a parent array job after applying fixes.
set -euo pipefail

PARENT_JOB="${1:-36003515}"
BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
OUT="${2:-${BASE}/outputs_hf}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
ONLY="${ONLY:-}"  # optional comma list, e.g. 139,144,149
DEPENDENCY="${DEPENDENCY:-}"

cd "${BASE}/repo"
# shellcheck disable=SC1091
source "${BASE}/env.sh"

export PARENT_JOB OUT ONLY
python <<'PY'
import os, re, subprocess
from pathlib import Path
job = os.environ["PARENT_JOB"]
out = Path(os.environ["OUT"])
only = {int(x) for x in os.environ.get("ONLY", "").split(",") if x.strip()}
text = subprocess.check_output(["sacct", "-j", job, "--format=JobID,State", "-n", "-P"], text=True)
failed = []
for line in text.strip().splitlines():
    jid, state = line.split("|")[:2]
    m = re.match(rf"{re.escape(job)}_(\d+)$", jid)
    if m and state == "FAILED":
        idx = int(m.group(1))
        if not only or idx in only:
            failed.append(idx)
failed = sorted(set(failed))
path = out / "failed_task_ids.txt"
path.write_text(",".join(map(str, failed)) + ("\n" if failed else ""))
print(f"count={len(failed)}")
print(",".join(map(str, failed)))
PY

IDS="$(tr -d '\n' < "${OUT}/failed_task_ids.txt")"
COUNT="$(python -c "import pathlib; t=pathlib.Path('${OUT}/failed_task_ids.txt').read_text().strip(); print(0 if not t else len(t.split(',')))")"
if [[ "${COUNT}" -eq 0 ]]; then
  echo "No matching FAILED tasks in ${PARENT_JOB}"
  exit 0
fi

export OUT
python <<'PY'
import json, os, shutil
from pathlib import Path
from lorasteer.config import config_hash, load_yaml

root = Path(os.environ["OUT"])
cfg_dir = root / "expanded_configs"
ids = [int(x) for x in (root / "failed_task_ids.txt").read_text().strip().split(",") if x]
for idx in ids:
    cfg_path = cfg_dir / f"run-{idx:04d}.yaml"
    if not cfg_path.exists():
        print("missing config", cfg_path)
        continue
    config = load_yaml(cfg_path)
    digest = config_hash(config)
    name = str(config.get("name", "experiment"))
    seed = int(config.get("seed", 42))
    run_id = str(config.get("run_id", f"{name}-s{seed}-{digest}"))
    run = root / run_id
    if not run.exists():
        print("no run dir", run_id)
        continue
    for fname in ("DONE.json", "state.json"):
        p = run / fname
        if p.exists():
            p.unlink()
            print("removed", p)
    ck = run / "checkpoints"
    if ck.exists():
        shutil.rmtree(ck)
        print("removed", ck)
PY

EXTRA=()
if [[ -n "${DEPENDENCY}" ]]; then
  EXTRA+=(--dependency="${DEPENDENCY}")
fi
echo "Resubmitting ${COUNT} tasks: ${IDS}%${MAX_PARALLEL} ${DEPENDENCY:+dep=$DEPENDENCY}"
sbatch \
  "${EXTRA[@]}" \
  --export=ALL,CREATE_BASE="${BASE}",OUTPUT_ROOT="${OUT}",CONFIG_DIR="${OUT}/expanded_configs" \
  --array="${IDS}%${MAX_PARALLEL}" \
  scripts/create/paper_array.sbatch
