#!/bin/bash -l
#SBATCH --job-name=e2e_hosted_peft
#SBATCH --account=default  # set to your site account before submit
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Stand up an author-owned PEFT OpenAI-compatible score endpoint on this node,
# probe score precision / Top-k stability / retry-latency, then run a short
# hosted extraction against the same base+adapter.
set -euo pipefail

USR="${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}"
REPO="${USR}/lorasteer_ndss_repo"
OUT="${OUT:-${USR}/lorasteer_out/sp27_e2e_hosted}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export HF_HOME="${USR}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TORCH_HOME="${HF_HOME}/torch"
export TMPDIR="${USR}/lorasteer_tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}/src"
module load cuda 2>/dev/null || true
mkdir -p "${OUT}" "${TMPDIR}"
cd "${REPO}"

BASE_MODEL="${BASE_MODEL:-NousResearch/Llama-2-7b-hf}"
ADAPTER="${ADAPTER:-${CREATE_BASE:-$HOME/lorasteer_ndss}/repo/artifacts/victims/controlled_sft/step-final}"
PORT="${PORT:-8765}"
MODEL_ID="owned-peft-controlled-sft"

echo "=== $(date -Is) host=${HOSTNAME} adapter=${ADAPTER} ==="
nvidia-smi -L || true

python scripts/serve_peft_openai.py \
  --base-model "${BASE_MODEL}" \
  --adapter-path "${ADAPTER}" \
  --served-model-id "${MODEL_ID}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --device cuda:0 \
  --dtype float16 &
SERVER_PID=$!
cleanup() { kill "${SERVER_PID}" 2>/dev/null || true; }
trap cleanup EXIT

for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    echo "server ready after ${i}s"
    break
  fi
  sleep 1
  if [[ "${i}" -eq 90 ]]; then
    echo "server failed to become healthy" >&2
    exit 1
  fi
done
curl -s "http://127.0.0.1:${PORT}/health" | tee "${OUT}/health.json"

PROMPTS="${REPO}/artifacts/tasks/decision/attack_train_prompts.json"
if [[ ! -f "${PROMPTS}" ]]; then
  PROMPTS="${REPO}/data/prompt_sets/locked_prompts.json"
fi

export LORASTEER_AUTHORIZED_ENDPOINT=1
export LORASTEER_API_KEY=owned-local

python scripts/e2e_hosted_score_probe.py \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "${MODEL_ID}" \
  --api-key owned-local \
  --prompts "${PROMPTS}" \
  --n-prompts 32 \
  --repeats 5 \
  --top-k 10 \
  --retry-attempts 3 \
  --inject-delay-seconds 0.05 \
  --output "${OUT}/stability.json"

# Short hosted extraction (budget 500) via the real HTTP score surface.
python - <<PY
import copy, json
from pathlib import Path
from lorasteer.config import load_yaml, save_yaml
from lorasteer.experiments.runner import run_experiment

base = load_yaml("configs/experiments/hf_base.yaml")
cfg = copy.deepcopy(base)
cfg["name"] = "e2e-hosted-spwr"
cfg["seed"] = 42
cfg["model"]["victim"]["adapter_path"] = "${ADAPTER}"
cfg["model"]["victim"]["trainable"] = False
cfg["model"]["victim"]["randomize_adapter"] = False
cfg["model"]["victim"]["device"] = "cuda:1"
cfg["model"]["proxy"]["device"] = "cuda:1"
cfg["model"]["proxy"]["trainable"] = True
cfg["model"]["proxy"]["randomize_adapter"] = False
cfg["oracle"] = {
    "kind": "hosted",
    "top_k": 10,
    "score_type": "logprob",
    "temperature": 1.0,
    "averaging_repeats": 1,
    "hosted": {
        "base_url": "http://127.0.0.1:${PORT}/v1",
        "model": "${MODEL_ID}",
        "api_key_env": "LORASTEER_API_KEY",
        "acknowledge_owned_endpoint": True,
        "timeout_seconds": 120.0,
    },
}
cfg["attack"] = {
    "method": "lora_steer_spwr",
    "total_budget": 500,
    "probe_budget": 0,
    "init": "random",
    "query_selection": "sequential",
    "objective": "fvccd",
    "train": {"batch_size": 2, "epochs": 2, "lr": 1e-4, "objective": "fvccd"},
}
cfg["defense"] = {"kind": "none"}
cfg["evaluation"] = {"split": "dev", "batch_size": 4, "top_k": 10}
out = Path("${OUT}/extract")
out.mkdir(parents=True, exist_ok=True)
save_yaml(cfg, out / "config.yaml")
run_dir = run_experiment(cfg, output_root=out)
print("run_dir", run_dir)
PY

python - <<PY
import json
from pathlib import Path
out = Path("${OUT}")
stab = json.loads((out / "stability.json").read_text())
mets = sorted(out.glob("extract/*/metrics.json"))
ext = json.loads(mets[0].read_text()) if mets else {}
summary = {
    "stability": {k: stab[k] for k in stab if k != "per_prompt"},
    "extraction": {k: ext.get(k) for k in ("top1", "top10_overlap", "top1_overlap", "victim_calls", "centered_mse", "kl")},
}
(out / "e2e_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY

echo "=== $(date -Is) done ==="
