#!/usr/bin/env bash
# Prefetch paper base models into HF_HOME on scratch.
set -euo pipefail

BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
# shellcheck disable=SC1091
source "${BASE}/env.sh"

python - <<'PY'
from huggingface_hub import snapshot_download
# meta-llama/Llama-2-7b-hf is gated=manual; use public mirror until Meta license is accepted.
models = [
    "NousResearch/Llama-2-7b-hf",
    "mistralai/Mistral-7B-v0.1",
    "Qwen/Qwen2-7B",
]
for name in models:
    print(f"=== prefetch {name} ===", flush=True)
    snapshot_download(repo_id=name)
print("done")
PY
