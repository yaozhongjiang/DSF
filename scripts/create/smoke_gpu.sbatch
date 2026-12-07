#!/bin/bash -l
#SBATCH --job-name=lorasteer-smoke
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/smoke_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/smoke_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
nvidia-smi -L
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "ngpu", torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count() >= 2
from transformers import AutoConfig
name = "NousResearch/Llama-2-7b-hf"
cfg = AutoConfig.from_pretrained(name)
print("config_ok", name, cfg.vocab_size)
print("SMOKE_OK")
PY
