#!/usr/bin/env bash
# RQ3 pipeline from Windows Git Bash: for each training size, LoRA-train in WSL, merge, then evaluate on
# Windows (step / ground / play). Every stage is skipped when its output already exists.
#   bash scripts/run_rq3.sh                 (sizes: 200 1000 5000)
#   SIZES="200" bash scripts/run_rq3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
WIN_PY=".venv/Scripts/python.exe"
for N in ${SIZES:-200 1000 5000}; do
  CK="checkpoints/rq3_n$N"
  if [ ! -f "$CK/config.json" ]; then
    echo "=== train n=$N  $(date '+%F %T')"
    wsl -e bash -lc "cd /mnt/d/VisionGameAgent && bash scripts/train_rq3.sh $N" > "results/rq3_n${N}_train.log" 2>&1 \
      || { echo "train n=$N failed (results/rq3_n${N}_train.log)"; exit 1; }
    RUN="$(wsl -e bash -lc "ls -d \$HOME/showui-train/runs/rq3_n$N/*/ | tail -1")"
    echo "=== merge $RUN -> $CK"
    wsl -e bash -lc "cd /mnt/d/VisionGameAgent && bash scripts/wsl_py.sh scripts/merge_lora.py '$RUN' '$CK' --base models/ShowUI-2B" \
      > "results/rq3_n${N}_merge.log" 2>&1 || { echo "merge n=$N failed"; exit 1; }
  fi
  for T in step ground play; do
    OUT="results/rq3_n${N}_$T.jsonl"
    [ -f "${OUT%.jsonl}.summary.json" ] && continue
    echo "=== eval n=$N $T  $(date '+%F %T')"
    "$WIN_PY" scripts/eval_minesweeper.py --agent showui --task "$T" --model-dir "$CK" --out "$OUT" \
      > "results/rq3_n${N}_$T.log" 2>&1 || { echo "eval n=$N $T failed"; exit 1; }
  done
done
echo "=== done $(date '+%F %T')"
