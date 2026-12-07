#!/usr/bin/env bash
#SBATCH --job-name=ls-scale13
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=${CREATE_BASE:-$HOME/lorasteer_ndss}/logs/scale13_%j.out
#SBATCH --error=${CREATE_BASE:-$HOME/lorasteer_ndss}/logs/scale13_%j.err

set -euo pipefail
BASE=${CREATE_BASE:-$HOME/lorasteer_ndss}
cd "$BASE/repo"
source "$BASE/env.sh"
OUT="$BASE/outputs_hf/fill_dash"
mkdir -p "$OUT" /tmp/lorasteer_scale13
export TMPDIR=/tmp/lorasteer_scale13
# Prefer classical HTTP downloads on compute nodes (Xet mid-download kills left .incomplete).
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

# Prefer publicly mirrored 13B weights if Meta gate blocks.
MODEL="${SCALE13_MODEL:-NousResearch/Llama-2-13b-hf}"
python - <<'PY'
import os, sys, traceback
from pathlib import Path
from huggingface_hub import snapshot_download

model = os.environ.get("SCALE13_MODEL", "NousResearch/Llama-2-13b-hf")
# Skip redundant pytorch .bin shards (~26GB); transformers loads safetensors.
ignore = ["*.bin", "*.bin.index.json", "pytorch_model*"]
print("prefetch", model, "ignore", ignore, flush=True)
try:
    # Prefer cache filled on the login node; only hit the network if incomplete.
    try:
        path = snapshot_download(
            model,
            local_files_only=True,
            ignore_patterns=ignore,
        )
        print("cache hit", path, flush=True)
    except Exception as e:
        print("cache miss:", type(e).__name__, e, flush=True)
        path = snapshot_download(
            model,
            ignore_patterns=ignore,
            resume_download=True,
        )
        print("downloaded", path, flush=True)
    # Sanity: require weight shards.
    root = Path(path)
    shards = list(root.glob("model-*.safetensors")) + list(root.glob("*.safetensors"))
    shards = [p for p in shards if p.name != "model.safetensors.index.json"]
    print("shards", len(shards), [p.name for p in shards], flush=True)
    if len(shards) < 1:
        raise RuntimeError(f"no safetensors shards under {root}")
except Exception:
    traceback.print_exc()
    sys.exit(1)
print("done prefetch", flush=True)
PY

python - <<PY
import yaml, json, subprocess, traceback, sys
from pathlib import Path
base=yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
model="${MODEL}"
cfg=dict(base)
cfg["name"]="scale-llama2-13b"
cfg["seed"]=42
cfg["model"]["victim"].update({
  "model_name_or_path": model,
  "device": "cuda:0",
  "dtype": "float16",
  "trainable": False,
})
cfg["model"]["proxy"].update({
  "model_name_or_path": model,
  "device": "cuda:1",
  "dtype": "float16",
  "trainable": True,
})
cfg["attack"]["method"]="lora_steer_spwr"
cfg["attack"]["total_budget"]=2000
path=Path("/tmp/lorasteer_scale13/scale13.yaml")
path.write_text(yaml.safe_dump(cfg))
try:
  subprocess.check_call(["python","-m","lorasteer.cli","run","--config",str(path),"--output-root","outputs_hf"])
except Exception:
  traceback.print_exc()
  sys.exit(1)
PY

python - <<'PY'
import json, traceback, sys
from pathlib import Path
from lorasteer.config import config_hash, load_yaml
try:
  cfg=load_yaml("/tmp/lorasteer_scale13/scale13.yaml")
  digest=config_hash(cfg)
  rid=str(cfg.get("run_id", f"{cfg['name']}-s{cfg.get('seed',42)}-{digest}"))
  root=Path("${CREATE_BASE:-$HOME/lorasteer_ndss}/outputs_hf")
  m=json.loads((root/rid/"metrics.json").read_text())
  from safetensors.torch import load_file
  adapter=root/rid/"proxy_adapter"
  files=list(adapter.glob("*.safetensors"))
  n=0
  if files:
    state=load_file(str(files[0]))
    n=sum(v.numel() for v in state.values())
  out={
    "scale":"13B/14B",
    "adapter_params": n,
    "top1": m.get("top1"),
    "top10": m.get("top10_overlap"),
    "raw": m.get("raw_mse"),
    "run_id": rid,
  }
  Path("${CREATE_BASE:-$HOME/lorasteer_ndss}/outputs_hf/fill_dash/scale_13b.json").write_text(json.dumps(out, indent=2))
  print(out, flush=True)
except Exception:
  traceback.print_exc()
  sys.exit(1)
PY
