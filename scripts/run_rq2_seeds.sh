#!/usr/bin/env bash
# RQ2 repeated seeds, end to end: train -> merge LoRA -> ScreenSpot eval, for every (seed, arm).
#   wsl -e bash scripts/run_rq2_seeds.sh            # SEEDS="1 2", ARMS="off ui rand"
# Same scale as the first run (EPOCHS=1 STEPS=300 ACCUM=4). Outputs:
#   results/train_rq2_<arm>_s<seed>.log, results/rq2_stats_<arm>_s<seed>.json (VRAM via max_memory_allocated),
#   checkpoints/rq2_<arm>_s<seed>/, results/rq2_<arm>_s<seed>.jsonl + .summary.json
cd "$(dirname "$0")/.."
sed -i 's/\r$//' scripts/*.sh
export SEEDS="${SEEDS:-1 2}" ARMS="${ARMS:-off ui rand}"
echo "=== train start $(date -Is)"
bash scripts/train_rq2_all.sh
echo "=== merge start $(date -Is)"
bash scripts/merge_rq2_all.sh
for SEED in $SEEDS; do
  for ARM in $ARMS; do
    TAG="${ARM}_s${SEED}"
    echo "=== eval $TAG start $(date -Is)"
    bash scripts/wsl_py.sh scripts/eval_screenspot.py --model-dir "checkpoints/rq2_$TAG" \
      --out "results/rq2_$TAG.jsonl" > "results/eval_rq2_$TAG.log" 2>&1
    echo "=== eval $TAG exit $? $(date -Is)"
  done
done
echo "=== all done $(date -Is)"
