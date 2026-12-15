#!/usr/bin/env bash
# RQ3: LoRA fine-tune ShowUI-2B on a game dataset in ShowUI format. Inside WSL2:
#   bash scripts/train_rq3.sh <200|1000|5000> [extra train.py args]
#   GAME=FindIt TAG_PREFIX=rq3f bash scripts/train_rq3.sh 1000      (default GAME=Minesweeper, TAG_PREFIX=rq3)
#
# init      showlab/ShowUI-2B (we adapt the released GUI model to the game; no token selection, as released)
# LoRA      rank 8, alpha 16, language model only: the author's advice for single-GPU training on top of
#           ShowUI-2B (issue #49), lr 1e-4 as in the paper
# length    EPOCHS passes over the N training states (default 3): N/2 optimizer steps per epoch at
#           batch 1 x grad-accumulation 2. Same number of epochs for every N, so larger N = more steps.
# data      one image per sample, one safe cell drawn per sample (num_turn 1); no cropping, since a crop
#           would cut the board; uniform prompt = the evaluation prompt.
set -euo pipefail
N="${1:?training size: 200|1000|5000}"; shift || true
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HOME/showui-train/.venv/bin/python"
export CUDA_HOME="${CUDA_HOME:-$HOME/showui-train/cuda-stub}"
EPOCHS="${EPOCHS:-3}"; STEPS=$(( N / 2 ))
RUN_DIR="${RUN_DIR:-$HOME/showui-train/runs}"; SEED="${SEED:-1}"
GAME="${GAME:-Minesweeper}"; TAG="${TAG_PREFIX:-rq3}_n${N}"

cd "$ROOT"
PYTHONPATH="$ROOT/src" "$PY" -m showui_game.train_launcher \
  --init_weights "$ROOT/models/ShowUI-2B" --enable_efficient_sdp --keep_last_ckpt --seed "$SEED" \
  --dataset_folder "showui-desktop=$GAME" \
  --step_log "$ROOT/results/${TAG}_steps.csv" -- \
  --model_id='showlab/ShowUI-2B' --version='showlab/ShowUI-2B' \
  --dataset_dir="$ROOT/data" --log_base_dir="$RUN_DIR" --exp_id="$TAG" \
  --epochs="$EPOCHS" --steps_per_epoch="$STEPS" --batch_size=1 --grad_accumulation_steps=2 \
  --model_max_length=8192 \
  --train_dataset=showui-desktop --train_json="hf_train_${N}" --train_ratio=1 \
  --val_dataset=screenspot --no_eval --precision=bf16 --attn_imple=sdpa --workers=0 \
  --lora_r=8 --lora_alpha=16 \
  --min_visual_tokens=256 --max_visual_tokens=1344 \
  --num_turn=1 --crop_min=1 --crop_max=1 --random_sample --record_sample \
  --lr=0.0001 --uniform_prompt --ds_zero=zero2 --gradient_checkpointing \
  --lm_skip_layer='[1,28,0]' --lm_skip_ratio=0 "$@"
