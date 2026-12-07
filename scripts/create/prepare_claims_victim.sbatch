#!/bin/bash -l
#SBATCH --job-name=prep_claims
#SBATCH --account=default  # set to your site account before submit
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
USR="${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}"
REPO="${USR}/lorasteer_ndss_repo"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export HF_HOME="${USR}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TMPDIR="${USR}/lorasteer_tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
module load cuda 2>/dev/null || true
cd "${REPO}"
ART="/scratch/users/${USER}/lorasteer_artifacts_local"
MODEL="${BASE_MODEL:-NousResearch/Llama-2-7b-hf}"
mkdir -p "${ART}/tasks" "${ART}/victims"

python scripts/prepare_private_asset_task.py \
  --asset private_claims \
  --output-root "${ART}/tasks" \
  --train-size 8000 \
  --eval-size 300 \
  --seed 42

python scripts/prepare_claims_combo_split.py \
  --output "${ART}/tasks/claims_cd" \
  --pool-size 2400 \
  --seed 2027

if [[ ! -f "${ART}/tasks/decision_cd/attack_train_prompts.json" ]]; then
  python scripts/prepare_decision_combo_split.py --output "${ART}/tasks/decision_cd"
fi

# Fresh train (harder sparse rule needs more epochs / lower LR).
rm -rf "${ART}/victims/claims"
python scripts/train_victim_adapter.py \
  --model "${MODEL}" \
  --train-jsonl "${ART}/tasks/claims/train.jsonl" \
  --output-dir "${ART}/victims/claims" \
  --epochs 20 \
  --batch-size 4 \
  --max-length 384 \
  --lr 1e-4 \
  --rank 16 \
  --alpha 32

# Gate via triangle metrics (same pattern as decision), not evaluate_task's hard raise.
python - <<PY
import json
from pathlib import Path
from lorasteer.data.task_io import load_task_records
from lorasteer.evaluation.task_runner import _score_label_triangle
from lorasteer.models.factory import build_backend
from lorasteer.models.views import AdapterDisabledView

model = "${MODEL}"
adapter = "${ART}/victims/claims"
records = load_task_records(Path("${ART}/tasks/claims/task_eval.json"))
victim = build_backend({
    "backend": "hf", "model_name_or_path": model, "device": "cuda:0", "dtype": "float16",
    "rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"],
    "trainable": False, "max_length": 384, "adapter_path": adapter,
})
metrics, _ = _score_label_triangle(victim, victim, AdapterDisabledView(victim), records, batch_size=4)
acc = float(metrics.get("score_victim_label_accuracy", 0.0))
bv = float(metrics.get("agreement_base_victim", 1.0))
report = {
    **{k: metrics.get(k) for k in (
        "score_victim_label_accuracy", "score_base_label_accuracy",
        "agreement_base_victim", "pda", "pur",
    )},
    "pass_victim_acc": acc >= 0.90,
    "pass_base_gap": bv <= 0.70,
}
report["pass"] = bool(report["pass_victim_acc"] and report["pass_base_gap"])
Path("${ART}/victims/claims/gate.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
if not report["pass"]:
    raise SystemExit(f"claims victim gate failed: acc={acc} U(B,V)={bv}")
PY

mkdir -p "${REPO}/artifacts/victims" "${REPO}/artifacts/tasks"
ln -sfn "${ART}/victims/claims" "${REPO}/artifacts/victims/claims"
ln -sfn "${ART}/tasks/claims" "${REPO}/artifacts/tasks/claims"
ln -sfn "${ART}/tasks/claims_cd" "${REPO}/artifacts/tasks/claims_cd"
echo "claims victim ready"
