#!/usr/bin/env bash
#SBATCH --job-name=ls-dp-opt
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=${CREATE_BASE:-$HOME/lorasteer_ndss}/logs/dp_opt_%j.out
#SBATCH --error=${CREATE_BASE:-$HOME/lorasteer_ndss}/logs/dp_opt_%j.err

set -euo pipefail
BASE=${CREATE_BASE:-$HOME/lorasteer_ndss}
cd "$BASE/repo"
source "$BASE/env.sh"
OUT="$BASE/outputs_hf/fill_dash"
ART="$BASE/repo/artifacts"
mkdir -p "$OUT" "$ART/victims/sst2_dp" "$ART/victims/sst2_nonprivate"

# Train non-private SST-2 victim if missing
if [[ ! -f "$ART/victims/sst2/adapter_config.json" && ! -f "$ART/victims/sst2/TRAINING_DONE" ]]; then
  echo "SST2 victim missing; expecting pre-trained artifacts/victims/sst2"
fi

# Train DP victim (short)
python scripts/train_dp_victim_adapter.py \
  --model NousResearch/Llama-2-7b-hf \
  --train-jsonl "$ART/tasks/sst2/train.jsonl" \
  --output-dir "$ART/victims/sst2_dp" \
  --device cuda:0 \
  --epochs 1 \
  --batch-size 2 \
  --max-length 256 \
  --noise-multiplier 1.0 \
  --delta 1e-5 \
  --seed 42

# Also ensure a non-private mirror path for table (reuse sst2 if present)
if [[ -d "$ART/victims/sst2" && ! -e "$ART/victims/sst2_nonprivate/adapter_config.json" ]]; then
  cp -a "$ART/victims/sst2/." "$ART/victims/sst2_nonprivate/" || true
fi

# Run SPWR against DP and non-private victims (1 seed each for table)
python - <<'PY'
import yaml, subprocess, json
from pathlib import Path
base=yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
dp=yaml.safe_load(Path("configs/experiments/dp_sst2_spwr.yaml").read_text())
for tag, adapter in [("nonprivate", "artifacts/victims/sst2"), ("dp", "artifacts/victims/sst2_dp")]:
    cfg={**base, **dp}
    cfg["name"]=f"dp-table-{tag}"
    cfg["seed"]=42
    cfg["model"]={"victim": {**base["model"]["victim"], **dp.get("model",{}).get("victim",{}), "adapter_path": adapter, "randomize_adapter": False, "trainable": False, "device":"cuda:0"},
                  "proxy": {**base["model"]["proxy"], "device":"cuda:1", "trainable": True}}
    cfg["attack"]={**base.get("attack",{}), **dp.get("attack",{})}
    cfg["task_evaluation"]=dp.get("task_evaluation",{})
    cfg["data"]={**base.get("data",{}), **dp.get("data",{})}
    cfg["output_root"]="outputs_hf"
    path=Path(f"/tmp/dp_run_{tag}.yaml")
    path.write_text(yaml.safe_dump(cfg))
    print("running", tag)
    subprocess.check_call(["python", "-m", "lorasteer.cli", "run", "--config", str(path), "--output-root", "outputs_hf"])
PY

# Collect metrics into fill_dash
python - <<'PY'
import json
from pathlib import Path
from lorasteer.config import config_hash, load_yaml
root=Path("${CREATE_BASE:-$HOME/lorasteer_ndss}/outputs_hf")
out={}
for tag in ["nonprivate","dp"]:
    cfg=load_yaml(f"/tmp/dp_run_{tag}.yaml")
    digest=config_hash(cfg)
    rid=str(cfg.get("run_id", f"{cfg['name']}-s{cfg.get('seed',42)}-{digest}"))
    m=json.loads((root/rid/"metrics.json").read_text())
    task={}
    tp=root/rid/"task_metrics.json"
    if tp.exists(): task=json.loads(tp.read_text())
    out[tag]={"metrics": m, "task": task, "run_id": rid}
Path("${CREATE_BASE:-$HOME/lorasteer_ndss}/outputs_hf/fill_dash/dp_optional.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2)[:2000])
PY
