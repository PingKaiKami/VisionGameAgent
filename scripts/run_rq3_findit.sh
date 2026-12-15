#!/usr/bin/env bash
# RQ3 Find-It pipeline from Windows Git Bash: for each training size, LoRA-train in WSL, merge, then evaluate
# on Windows (step on both art styles, play). Stages whose output exists are skipped.
#   bash scripts/run_rq3_findit.sh            (sizes: 200 1000 5000)
set -uo pipefail
cd "$(dirname "$0")/.."
WIN_PY=".venv/Scripts/python.exe"

evaluate() {  # <tag> <model dir>
  local TAG="$1" MD="$2"
  for T in step step_alt play; do
    OUT="results/rq3f_${TAG}_$T.jsonl"
    [ -f "${OUT%.jsonl}.summary.json" ] && continue
    case "$T" in
      step)     ARGS=(--task step) ;;
      step_alt) ARGS=(--task step --states test_alt_states.json) ;;
      play)     ARGS=(--task play) ;;
    esac
    echo "=== eval $TAG $T  $(date '+%F %T')"
    "$WIN_PY" scripts/eval_findit.py --agent showui --model-dir "$MD" "${ARGS[@]}" --out "$OUT" \
      > "results/rq3f_${TAG}_$T.log" 2>&1 || { echo "eval $TAG $T failed"; exit 1; }
  done
}

evaluate zeroshot models/ShowUI-2B
for N in ${SIZES:-200 1000 5000}; do
  CK="checkpoints/rq3f_n$N"
  if [ ! -f "$CK/config.json" ]; then
    echo "=== train n=$N  $(date '+%F %T')"
    wsl -e bash -lc "cd /mnt/d/VisionGameAgent && GAME=FindIt TAG_PREFIX=rq3f bash scripts/train_rq3.sh $N" \
      > "results/rq3f_n${N}_train.log" 2>&1 || { echo "train n=$N failed (results/rq3f_n${N}_train.log)"; exit 1; }
    RUN="$(wsl -e bash -lc "ls -d \$HOME/showui-train/runs/rq3f_n$N/*/ | tail -1")"
    echo "=== merge $RUN -> $CK"
    wsl -e bash -lc "cd /mnt/d/VisionGameAgent && bash scripts/wsl_py.sh scripts/merge_lora.py '$RUN' '$CK' --base models/ShowUI-2B" \
      > "results/rq3f_n${N}_merge.log" 2>&1 || { echo "merge n=$N failed"; exit 1; }
  fi
  evaluate "n$N" "$CK"
done
echo "=== done $(date '+%F %T')"
