#!/usr/bin/env bash
# Keep run_rq2_paper.sh going until STOP_AT, restarting it after a crash (it resumes from the last epoch
# checkpoint, so a crash costs at most the unfinished epoch).
# Why: on the RTX 5070 Ti box (WSL2, 31GB RAM) the training process's host RSS grew to ~30GB after ~8 epochs
# and the kernel OOM killer stopped it (2026-12-15). MALLOC_ARENA_MAX=2 limits glibc malloc fragmentation,
# the usual cause of RSS creep with many variable-size images; it does not change any computation.
# Host RSS of the trainer is logged every 60s to results/rq2p_s<SEED>_mem.csv to see whether it still grows.
#
#   SEED=2 EPOCHS=50 STEPS=250 STOP_AT=22:30 RUN_DIR=/mnt/d/VisionGameAgent/runs bash scripts/run_rq2_paper_autorestart.sh
set -uo pipefail
cd "$(dirname "$0")/.."
: "${STOP_AT:?set STOP_AT}" "${SEED:?set SEED}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
# torch >= 2.6 defaults torch.load to weights_only=True, and DeepSpeed's load_checkpoint does not override it,
# so resuming our own checkpoints fails with UnpicklingError on the 5070 Ti (torch 2.7.1; the 4070 has 2.5.1).
# These checkpoints are written by this training run itself, so loading them in full is safe.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
STOP_TS="$(date -d "$STOP_AT" +%s)"
MEM="results/rq2p_s${SEED}_mem.csv"
[ -f "$MEM" ] || echo "unix_time,pid,rss_mib" > "$MEM"
( while true; do
    for p in $(pgrep -f showui_game.train_launcher); do
      echo "$(date +%s),$p,$(( $(ps -o rss= -p "$p" 2>/dev/null || echo 0) / 1024 ))" >> "$MEM"
    done; sleep 60
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
for attempt in $(seq 1 20); do
  [ "$(date +%s)" -ge "$STOP_TS" ] && { echo "=== stop time reached"; break; }
  START=$(date +%s)
  echo "=== attempt $attempt $(date -Is)"
  bash scripts/run_rq2_paper.sh
  # a quick clean exit means nothing was left to do (all arms finished)
  [ $(( $(date +%s) - START )) -lt 120 ] && { echo "=== nothing left to run"; break; }
  grep -q "out of memory\|Killed" <(dmesg 2>/dev/null | tail -5) && echo "=== host OOM seen in dmesg"
done
echo "=== autorestart exit $(date -Is)"
