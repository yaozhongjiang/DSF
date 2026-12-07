#!/usr/bin/env bash
# Expand + submit PrivateAssetBench (+ optional PUR budget curve).
# Outputs go to project Ceph volume via paths.sh (never $HOME).
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.sh"
BASE="${CREATE_BASE}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${1:-${BASE}/outputs_hf_pab}"
INCLUDE_BUDGET="${INCLUDE_BUDGET:-1}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"

cd "$REPO"
mkdir -p "$OUTPUT_ROOT" "${BASE}/logs"
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

python - <<PY
from pathlib import Path
import json
from lorasteer.config import save_yaml
from lorasteer.experiments.suite import expand_suite

repo = Path("${REPO}")
out = Path("${OUTPUT_ROOT}")
expanded = out / "expanded_configs"
expanded.mkdir(parents=True, exist_ok=True)
suites = ["configs/suites/paper_private_asset_bench_hf.yaml"]
if "${INCLUDE_BUDGET}" == "1":
    suites.append("configs/suites/paper_private_asset_budget_hf.yaml")
manifest = []
index = 0
for rel in suites:
    for config in expand_suite(repo / rel):
        config["keep_proxy_adapter"] = False
        path = expanded / f"run-{index:04d}.yaml"
        save_yaml(config, path)
        manifest.append({"index": index, "name": config.get("name"), "suite": rel, "config": str(path)})
        index += 1
(out / "array_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"expanded {index} runs -> {expanded}")
PY

N="$(python3 -c "import json; print(len(json.load(open('${OUTPUT_ROOT}/array_manifest.json'))))")"
LAST=$((N - 1))
echo "Submitting PrivateAssetBench array 0-${LAST}%${MAX_PARALLEL} → ${OUTPUT_ROOT} (CREATE_BASE=${BASE})"
sbatch \
  --export=ALL,CREATE_BASE="${BASE}",OUTPUT_ROOT="${OUTPUT_ROOT}",CONFIG_DIR="${OUTPUT_ROOT}/expanded_configs" \
  --array="0-${LAST}%${MAX_PARALLEL}" \
  "${REPO}/scripts/create/paper_array.sbatch"
