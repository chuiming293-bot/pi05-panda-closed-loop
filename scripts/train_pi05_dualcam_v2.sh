#!/usr/bin/env bash
set -euo pipefail

# Verified V2 configuration: QUANTILES normalization + VLM attention & full Expert LoRA
# Achieves 9/10 (90%) fixed & 9/10 (90%) randomized strict 2.0s hold on single NVIDIA A10 (~9.9 GB VRAM).

VENV="${VENV:-/mnt/workspace/pi05_a10_env}"
DATA="${DATA:-/mnt/workspace/pi05_dualcam_lerobot_dataset}"
BASE="${BASE:-/mnt/workspace/models/pi05_base}"
TOKENIZER="${TOKENIZER:-/mnt/workspace/models/paligemma-3b-pt-224}"
OUT="${OUT:-/mnt/workspace/pi05_panda_lora_dualcam_v2}"

STEPS="${STEPS:-6000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SAVE_FREQ="${SAVE_FREQ:-2000}"
WARMUP_STEPS="${WARMUP_STEPS:-300}"
LR="${LR:-5e-5}"
DECAY_LR="${DECAY_LR:-5e-6}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"$VENV/bin/lerobot-train" \
  --dataset.repo_id=local/pi05_panda_dualcam_strict \
  --dataset.root="$DATA" \
  --policy.type=pi05 \
  --policy.pretrained_path="$BASE" \
  --policy.text_tokenizer_name="$TOKENIZER" \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.empty_cameras=0 \
  --policy.normalization_mapping='{"ACTION":"QUANTILES","STATE":"QUANTILES","VISUAL":"IDENTITY"}' \
  --policy.optimizer_lr="$LR" \
  --policy.scheduler_warmup_steps="$WARMUP_STEPS" \
  --policy.scheduler_decay_steps="$STEPS" \
  --policy.scheduler_decay_lr="$DECAY_LR" \
  --peft.method_type=LORA \
  --peft.r="$LORA_R" \
  --peft.lora_alpha="$LORA_ALPHA" \
  --peft.target_modules='(.*\.language_model\..*\.(q|k|v|o)_proj|.*\.gemma_expert\..*\.(q|k|v|o|gate|up|down)_proj|.*multi_modal_projector\.linear|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))' \
  --batch_size="$BATCH_SIZE" \
  --num_workers=4 \
  --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" \
  --policy.push_to_hub=false \
  --output_dir="$OUT" \
  --job_name=pi05_panda_dualcam_v2
