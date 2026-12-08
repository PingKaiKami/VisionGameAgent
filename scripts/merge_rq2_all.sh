#!/usr/bin/env bash
# Merge the latest run of each RQ2 arm into checkpoints/rq2_<arm>: wsl -e bash scripts/merge_rq2_all.sh
cd "$(dirname "$0")/.."
for ARM in ${ARMS:-off ui rand}; do
  RUN="$(ls -d "$HOME"/showui-train/runs/rq2_"$ARM"/*/ | sort | tail -1)"
  echo "=== merge $ARM from $RUN"
  bash scripts/wsl_py.sh scripts/merge_lora.py "$RUN" "checkpoints/rq2_$ARM" || exit 1
  bash scripts/wsl_py.sh scripts/check_lora_ckpt.py "$RUN" 2>&1 | tail -3
done
