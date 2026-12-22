#!/usr/bin/env bash
# RQ2 LoRA training on ShowUI-desktop, inside WSL2.
#   bash scripts/train_rq2.sh <arm> [extra train.py args...]
# arms (see docs/final_project_plan.md, RQ2):
#   off   token selection off          --lm_skip_layer='[1,28,0]'
#   ui    UI-graph token selection     --lm_skip_layer='[1,28,1]' --lm_skip_ratio=0.5
#   rand  random control               same budget as ui, tokens picked at random (launcher --random_select;
#         ShowUI's own --uigraph_rand is a no-op in the pinned code, see src/showui_game/selection.py)
# Scale is set by EPOCHS / STEPS / ACCUM (defaults = small pipeline check, not the final experiment).
set -euo pipefail
ARM="${1:?arm: off|ui|rand}"; shift || true
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HOME/showui-train/.venv/bin/python"
export CUDA_HOME="${CUDA_HOME:-$HOME/showui-train/cuda-stub}"  # version-only nvcc stub, see wsl_setup.sh
EPOCHS="${EPOCHS:-1}"; STEPS="${STEPS:-20}"; ACCUM="${ACCUM:-2}"; SEED_PORT="${MASTER_PORT:-29511}"
RUN_DIR="${RUN_DIR:-$HOME/showui-train/runs}"
# SEED=N: seeded run, exp_id rq2_<arm>_s<N>, VRAM/time stats in results/rq2_stats_<arm>_s<N>.json.
# Unset: the original unseeded naming (rq2_<arm>).
if [ -n "${SEED:-}" ]; then
  EXP="rq2_${ARM}_s${SEED}"; SEED_OPTS=(--seed "$SEED" --seed_once)
else
  EXP="rq2_${ARM}"; SEED_OPTS=()
fi

case "$ARM" in
  off)  SEL=(--lm_skip_layer='[1,28,0]' --lm_skip_ratio=0); ARM_OPTS=() ;;
  ui)   SEL=(--lm_skip_layer='[1,28,1]' --lm_skip_ratio=0.5 --uimask_ratio=0.5); ARM_OPTS=() ;;
  rand) SEL=(--lm_skip_layer='[1,28,1]' --lm_skip_ratio=0.5 --uimask_ratio=0.5); ARM_OPTS=(--random_select) ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac

cd "$ROOT"
MASTER_PORT="$SEED_PORT" PYTHONPATH="$ROOT/src" "$PY" -m showui_game.train_launcher \
  --init_weights "$ROOT/models/Qwen2-VL-2B-Instruct" ${LAUNCH_OPTS:---enable_efficient_sdp} "${ARM_OPTS[@]}" \
  "${SEED_OPTS[@]}" --stats_json "$ROOT/results/rq2_stats_${EXP#rq2_}.json" -- \
  --model_id='showlab/ShowUI-2B' --version='showlab/ShowUI-2B' \
  --dataset_dir="$ROOT/data" --log_base_dir="$RUN_DIR" --exp_id="$EXP" \
  --epochs="$EPOCHS" --steps_per_epoch="$STEPS" --batch_size=1 --grad_accumulation_steps="$ACCUM" \
  --model_max_length=8192 --train_ratio=1 --train_dataset=showui-desktop --train_json=hf_train \
  --val_dataset=screenspot --no_eval --precision=bf16 --attn_imple=sdpa --workers=0 \
  --lora_r=8 --lora_alpha=16 --min_visual_tokens=256 --max_visual_tokens=1344 \
  --num_turn=100 --crop_min=0.5 --crop_max=1.5 --random_sample --record_sample \
  --lr=0.0001 --warmup_steps=5 --uniform_prompt --ds_zero=zero2 --gradient_checkpointing \
  "${SEL[@]}" "$@"
