#!/usr/bin/env bash
# Commit results + progress notes and push them to the temp branch (power-loss protection).
#   bash scripts/sync_temp.sh "message"     once
#   bash scripts/sync_temp.sh --loop 3600   now, then every N seconds
# Exits non-zero if the push fails; the commit stays local and the next call pushes it.
cd "$(dirname "$0")/.." || exit 1
BRANCH=temp
STATUS=results/session_status.txt

sync_once() (
  flock 9
  [ "$(git branch --show-current)" = "$BRANCH" ] || { echo "not on $BRANCH, refusing to commit"; exit 1; }
  {
    echo "updated: $(date -Is)"
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
    echo "--- run log"; tail -n 15 results/run_rq2_session.log 2>/dev/null
    echo "--- newest training/eval log"
    f="$(ls -t results/train_rq2_*_s*.log results/eval_rq2_*_s*.log 2>/dev/null | head -1)"
    [ -n "$f" ] && { echo "$f"; tail -c 600 "$f" | tr '\r' '\n' | tail -n 5; }
  } > "$STATUS"
  git add results docs scripts
  git commit -q -m "${1:-hourly progress} ($(date '+%F %H:%M'))"
  for i in 1 2 3; do
    GIT_TERMINAL_PROMPT=0 timeout 300 git push -q -u origin "$BRANCH" && { echo "$(date +%T) pushed $(git rev-parse --short HEAD)"; exit 0; }
    sleep 10
  done
  echo "$(date +%T) PUSH FAILED (commit kept locally)"; exit 1
) 9>.git/sync_temp.lock

if [ "${1:-}" = --loop ]; then
  while true; do sync_once "hourly progress"; sleep "${2:-3600}"; done
else
  sync_once "${1:-}"
fi
