#!/usr/bin/env bash
set -euo pipefail

VENV="${VENV:-/mnt/workspace/pi05_a10_env}"
OUT="${OUT:-/mnt/workspace/pi05_panda_lora_dualcam_v2}"
TRAIN_CFG="$OUT/checkpoints/last/pretrained_model/train_config.json"

if [ ! -f "$TRAIN_CFG" ]; then
  echo "Checkpoint config not found: $TRAIN_CFG" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"$VENV/bin/lerobot-train" \
  --config_path="$TRAIN_CFG" \
  --resume=true
