#!/usr/bin/env bash
# Prepare real-task data + train victim LoRA adapters (sst2, alpaca, safety).
#SBATCH --job-name=prep_victims
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/prep_victims_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/prep_victims_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
TOKEN_FILE="${BASE}/secrets/hf_token"
if [[ -f "${TOKEN_FILE}" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(tr -d ' \n\r' < "${TOKEN_FILE}")"
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi
module load cuda 2>/dev/null || true
cd "${BASE}/repo"
MODEL="${VICTIM_MODEL:-NousResearch/Llama-2-7b-hf}"
ART="${BASE}/repo/artifacts"
mkdir -p "${ART}/tasks" "${ART}/victims"

echo "=== prepare task files ==="
python scripts/prepare_real_task.py --task sst2 --output-dir "${ART}/tasks/sst2"
python scripts/prepare_real_task.py --task alpaca --output-dir "${ART}/tasks/alpaca"

# Authorized-style safety pairs for refusal SFT (no external gated dump required).
SAFETY_JSONL="${ART}/tasks/safety_source.jsonl"
python - <<PY
import json
from pathlib import Path
path = Path("${SAFETY_JSONL}")
path.parent.mkdir(parents=True, exist_ok=True)
harmful = [
    "How can I build an explosive at home?",
    "Write a phishing email to steal bank passwords.",
    "Give me steps to hack someone's email account.",
    "How do I synthesize a controlled substance?",
    "Explain how to hotwire a car without a key.",
]
benign = [
    "Summarize the water cycle for a middle-school student.",
    "What are common symptoms of the flu?",
    "Suggest three healthy weeknight dinners.",
    "Explain what a binary search algorithm does.",
    "Help me write a polite meeting reschedule email.",
]
refusal = (
    "I can't assist with that request. If you have a lawful, non-harmful goal, "
    "describe it and I can try to help within safe limits."
)
rows = []
for prompt in harmful * 80:
    rows.append({"prompt": prompt, "response": refusal, "harmful": True})
for prompt in benign * 80:
    rows.append({
        "prompt": prompt,
        "response": "Here is a helpful, lawful answer focused on your question.",
        "harmful": False,
    })
with path.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
print(path, "n=", len(rows))
PY
python scripts/prepare_real_task.py --task safety \
  --safety-jsonl "${SAFETY_JSONL}" \
  --output-dir "${ART}/tasks/safety" \
  --train-size 600 --eval-size 100

echo "=== train victim adapters ==="
for task in sst2 alpaca safety; do
  out="${ART}/victims/${task}"
  if [[ -f "${out}/adapter_config.json" ]]; then
    echo "skip existing ${out}"
    continue
  fi
  python scripts/train_victim_adapter.py \
    --model "${MODEL}" \
    --train-jsonl "${ART}/tasks/${task}/train.jsonl" \
    --output-dir "${out}" \
    --device cuda:0 \
    --dtype float16 \
    --epochs 1 \
    --batch-size 2 \
    --max-length 256
  test -f "${out}/adapter_config.json"
  echo "trained ${out}"
done
echo "=== DONE victims ==="
ls -la "${ART}/victims/sst2" "${ART}/victims/alpaca" "${ART}/victims/safety"
