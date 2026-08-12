#!/usr/bin/env bash
#SBATCH --job-name=lorasteer
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00

set -euo pipefail
CONFIG_DIR="${CONFIG_DIR:-outputs_hf/expanded_configs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_hf}"
CONFIG=$(printf "%s/run-%04d.yaml" "$CONFIG_DIR" "$SLURM_ARRAY_TASK_ID")
python -m lorasteer.cli run --config "$CONFIG" --output-root "$OUTPUT_ROOT"
