#!/usr/bin/env bash
# Merge the most advanced checkpoint of each RQ2 paper-config arm into checkpoints/rq2p_s<SEED>_<arm>.
#   SEED=1 bash scripts/merge_rq2_paper.sh        (inside WSL2)
cd "$(dirname "$0")/.."
SEED="${SEED:-1}"; RUN_DIR="${RUN_DIR:-$HOME/showui-train/runs}"
for ARM in ${ARMS:-off ui rand}; do
  RUN="$(for d in "$RUN_DIR/rq2p_s${SEED}_$ARM"/*/; do
           [ -f "$d/ckpt_model/latest" ] && echo "$(sed 's/global_step//' "$d/ckpt_model/latest") $d"
         done | sort -n | tail -1 | cut -d' ' -f2)"
  [ -n "$RUN" ] || { echo "no checkpoint for $ARM"; exit 1; }
  echo "=== merge s$SEED $ARM from $RUN"
  bash scripts/wsl_py.sh scripts/merge_lora.py "$RUN" "checkpoints/rq2p_s${SEED}_$ARM" || exit 1
done
