#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VENV="${VENV:-/mnt/workspace/pi05_a10_env}"
PYTHON="$VENV/bin/python"
RAW_DIR="${RAW_DIR:-/mnt/workspace/pi05_dualcam_raw}"
DATA_DIR="${DATA_DIR:-/mnt/workspace/pi05_dualcam_lerobot_dataset}"
EPISODES="${EPISODES:-120}"

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

if [ ! -f "$RAW_DIR/manifest.json" ]; then
  echo "[1/3] Collecting $EPISODES strict dual-camera demonstrations"
  "$PYTHON" "$SCRIPT_DIR/collect_dualcam.py" \
    --episodes "$EPISODES" \
    --seed 42 \
    --home-noise 0.06 \
    --settle-record-ticks 15 \
    --out "$RAW_DIR"
else
  echo "[1/3] Found existing $RAW_DIR/manifest.json, skipping collection"
fi

if [ ! -f "$DATA_DIR/meta/info.json" ]; then
  echo "[2/3] Converting dual-camera demonstrations to LeRobotDataset v3"
  "$PYTHON" "$SCRIPT_DIR/convert_dualcam_lerobot.py" \
    --raw "$RAW_DIR" \
    --out "$DATA_DIR" \
    --repo-id local/pi05_panda_dualcam_strict
else
  echo "[2/3] Found existing $DATA_DIR/meta/info.json, skipping conversion"
fi

echo "[3/3] Starting PI05 dual-camera V2 LoRA training"
DATA="$DATA_DIR" VENV="$VENV" bash "$SCRIPT_DIR/train_pi05_dualcam_v2.sh"
