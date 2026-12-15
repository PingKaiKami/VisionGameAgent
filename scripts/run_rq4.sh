#!/usr/bin/env bash
# RQ4 live runs (real mouse inside the game window). Move the mouse to a screen corner to abort.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
C="off:0-0,on:0-0,off:300-900,on:300-900"
G="${GAMES:-10}"
run() {  # <tag> <args...>
  local TAG="$1"; shift
  [ -f "results/rq4/$TAG.summary.json" ] && return
  echo "=== $TAG  $(date '+%F %T')"
  "$PY" scripts/rq4_findit_live.py --mode play --live --conditions "$C" --games "$G" --out "results/rq4/$TAG" "$@" \
    > "results/rq4/$TAG.log" 2>&1 || { echo "$TAG failed"; exit 1; }
}
run live_lora5000 --agent showui --model-dir checkpoints/rq3f_n5000
run live_zeroshot --agent showui --model-dir models/ShowUI-2B
run live_rule --agent rule
[ -f results/rq4/drills.json ] || { echo "=== drills  $(date "+%F %T")"; "$PY" scripts/rq4_safety_drills.py --out results/rq4/drills.json > results/rq4/drills.log 2>&1 || { echo "drills failed"; exit 1; }; }
echo "=== done $(date '+%F %T')"
