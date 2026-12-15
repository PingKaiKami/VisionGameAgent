#!/usr/bin/env bash
# Merge the latest run of each RQ2 arm into checkpoints/rq2_<arm>[_s<seed>]: wsl -e bash scripts/merge_rq2_all.sh
#   ARMS="off ui rand" (default)   SEEDS="1 2" (default: the unseeded runs)
cd "$(dirname "$0")/.."
for SEED in ${SEEDS:-none}; do
  [ "$SEED" = none ] && SEED=""
  for ARM in ${ARMS:-off ui rand}; do
    TAG="$ARM${SEED:+_s$SEED}"
    RUN="$(ls -d "$HOME"/showui-train/runs/rq2_"$TAG"/*/ | sort | tail -1)"
    echo "=== merge $TAG from $RUN"
    bash scripts/wsl_py.sh scripts/merge_lora.py "$RUN" "checkpoints/rq2_$TAG" || exit 1
    bash scripts/wsl_py.sh scripts/check_lora_ckpt.py "$RUN" 2>&1 | tail -3
  done
done
