#!/usr/bin/env bash
# RQ2, paper configuration (v2): token-selection ablation as described in the ShowUI paper, scaled down only
# in training length. Inside WSL2:
#   bash scripts/train_rq2_paper.sh <off|ui|rand> [extra train.py args]
#
# Followed from the paper (arXiv 2411.17465v1, Sec. 4 / App. B.1, Tab. 1, 6, g-i):
#   data      grounding mix: ShowUI-web (22K), AMEX (97K, element + functionality), ShowUI-desktop (OmniAct-diverse)
#             with balanced sampling 1:1:1
#   LoRA      rank 64, alpha 128, on the language model AND the visual encoder (--tune_visual_encoder)
#   optim     lr 1e-4, batch 1 per GPU, gradient accumulation 2, DeepSpeed ZeRO-2, SDPA attention
#   selection ratio 0.5 (Tab. i), cross-layer insertion = every other decoder layer, 14 of 28 (Tab. h)
#   init      Qwen2-VL-2B-Instruct
# Not stated in the paper, taken from the official TRAIN.md / train.py defaults:
#   max 1344 visual tokens, num_turn 100, crop 0.5-1.5, uniform prompt, warmup 100 steps (train.py default),
#   WarmupDecayLR, bf16 (paper used fp16 because V100s lack bf16; TRAIN.md uses bf16).
# Deviation forced by compute: total steps (EPOCHS x STEPS optimizer steps), single GPU.
# Replicates: SEED=1 on the RTX 4070, SEED=2,3 on the RTX 5070 Ti, identical steps on both machines.
set -euo pipefail
ARM="${1:?arm: off|ui|rand}"; shift || true
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HOME/showui-train/.venv/bin/python"
export CUDA_HOME="${CUDA_HOME:-$HOME/showui-train/cuda-stub}"
EPOCHS="${EPOCHS:-1}"; STEPS="${STEPS:-10}"
RUN_DIR="${RUN_DIR:-$HOME/showui-train/runs}"; SEED="${SEED:-1}"; TAG="${TAG:-rq2p_s${SEED}}"
CROSS="$(PYTHONPATH="$ROOT/src" "$PY" -c 'from showui_game.selection import CROSS_LAYERS; print(CROSS_LAYERS)')"

case "$ARM" in
  off)  SEL=(--lm_skip_layer='[1,28,0]' --lm_skip_ratio=0); ARM_OPTS=() ;;
  ui)   SEL=(--lm_skip_layer="$CROSS" --lm_skip_ratio=0.5 --uimask_ratio=0.5); ARM_OPTS=() ;;
  rand) SEL=(--lm_skip_layer="$CROSS" --lm_skip_ratio=0.5 --uimask_ratio=0.5); ARM_OPTS=(--random_select) ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac

cd "$ROOT"
PYTHONPATH="$ROOT/src" "$PY" -m showui_game.train_launcher \
  --init_weights "$ROOT/models/Qwen2-VL-2B-Instruct" --enable_efficient_sdp --keep_last_ckpt --seed "$SEED" \
  --step_log "$ROOT/results/${TAG}_${ARM}_steps.csv" --stop_at "${STOP_TS:-0}" "${ARM_OPTS[@]}" -- \
  ${RESUME:+--resume="$RESUME"} \
  --model_id='showlab/ShowUI-2B' --version='showlab/ShowUI-2B' \
  --dataset_dir="$ROOT/data" --log_base_dir="$RUN_DIR" --exp_id="${TAG}_${ARM}" \
  --epochs="$EPOCHS" --steps_per_epoch="$STEPS" --batch_size=1 --grad_accumulation_steps=2 \
  --model_max_length=8192 \
  --train_dataset=showui-web,amex,showui-desktop --train_json=hf_train,hf_train,hf_train --train_ratio=1,1,1 \
  --val_dataset=screenspot --no_eval --precision=bf16 --attn_imple=sdpa --workers=0 \
  --lora_r=64 --lora_alpha=128 --tune_visual_encoder \
  --min_visual_tokens=256 --max_visual_tokens=1344 \
  --num_turn=100 --crop_min=0.5 --crop_max=1.5 --random_sample --record_sample \
  --lr=0.0001 --uniform_prompt --ds_zero=zero2 --gradient_checkpointing \
  "${SEL[@]}" "$@"
