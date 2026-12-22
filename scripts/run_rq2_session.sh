#!/usr/bin/env bash
# RQ2 v1 seeds with a hard deadline. Each arm goes train -> merge -> export adapter -> ScreenSpot eval -> push,
# so a power cut costs at most the arm in progress. Safe to re-run: evaluated arms are skipped.
#   SEEDS="1 2 4" DEADLINE=22:30 bash scripts/run_rq2_session.sh
#   NO_SYNC=1 keeps results local (no commit, no push).
# Same fixed spec as docs/rq2_seed_runs.md (EPOCHS=1 STEPS=300 ACCUM=4).
cd "$(dirname "$0")/.." || exit 1
END="$(date -d "${DEADLINE:-22:30}" +%s)"
# minutes per arm incl. merge and eval: 2026-12-08 timings on this RTX 5070 Ti plus margin
declare -A NEED=([off]=90 [ui]=70 [rand]=57)
export EPOCHS=1 STEPS=300 ACCUM=4
push_results() { [ -n "${NO_SYNC:-}" ] || bash scripts/sync_temp.sh "$1"; }
exec > >(tee -a results/run_rq2_session.log) 2>&1

for SEED in ${SEEDS:-1 2 4}; do
  for ARM in off ui rand; do
    TAG="${ARM}_s${SEED}"
    [ -f "results/rq2_$TAG.summary.json" ] && { echo "=== $TAG already evaluated"; continue; }
    if [ $(( $(date +%s) + ${NEED[$ARM]} * 60 )) -gt "$END" ]; then
      echo "=== $TAG does not fit before the deadline, stopping $(date -Is)"; break 2
    fi
    echo "=== $TAG train start $(date -Is)"
    SEED=$SEED bash scripts/train_rq2.sh "$ARM" > "results/train_rq2_$TAG.log" 2>&1
    RC=$?; echo "=== $TAG train exit $RC $(date -Is)"
    [ $RC = 0 ] || { push_results "RQ2 $TAG training FAILED"; exit 1; }
    RUN="$(ls -d "$HOME"/showui-train/runs/rq2_"$TAG"/*/ | sort | tail -1)"
    bash scripts/wsl_py.sh scripts/merge_lora.py "$RUN" "checkpoints/rq2_$TAG" 2>&1 | tail -3
    bash scripts/wsl_py.sh scripts/check_lora_ckpt.py "$RUN" 2>&1 | tail -3
    bash scripts/wsl_py.sh scripts/export_lora_adapter.py "$RUN" "exports/rq2_$TAG.safetensors" 2>&1 | tail -1
    echo "=== $TAG eval start $(date -Is)"
    bash scripts/wsl_py.sh scripts/eval_screenspot.py --model-dir "checkpoints/rq2_$TAG" \
      --out "results/rq2_$TAG.jsonl" > "results/eval_rq2_$TAG.log" 2>&1
    RC=$?; echo "=== $TAG eval exit $RC $(date -Is)"
    tail -n 1 "results/eval_rq2_$TAG.log"
    push_results "RQ2 $TAG train + ScreenSpot eval"
    [ $RC = 0 ] || exit 1
  done
done
echo "=== session finished $(date -Is)"
