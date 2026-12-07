#!/usr/bin/env bash
# Tiny end-to-end training check: wsl -e bash scripts/wsl_smoke_train.sh <arm> [steps]
cd "$(dirname "$0")/.."
sed -i 's/\r$//' scripts/*.sh
ARM="${1:-off}"; STEPS="${2:-4}"
LOG="results/train_smoke_${ARM}${LOG_TAG:-}.log"
STEPS="$STEPS" ACCUM=1 LAUNCH_OPTS="${LAUNCH_OPTS:-}" timeout 1500 bash scripts/train_rq2.sh "$ARM" > "$LOG" 2>&1
echo "EXIT $?"
grep -v 'Name\]' "$LOG" | tail -40
