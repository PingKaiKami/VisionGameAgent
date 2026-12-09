#!/usr/bin/env bash
# Run (or continue) all three RQ2 paper-config arms for one seed, inside WSL2. Safe to re-run any time:
# finished arms are skipped and an unfinished arm resumes from its last epoch checkpoint.
#
#   SEED=2 STOP_AT=22:50 bash scripts/run_rq2_paper.sh
#
#   SEED      replicate (1 = RTX 4070, 2 and 3 = RTX 5070 Ti)
#   STOP_AT   HH:MM today (or any `date -d` string): no new epoch starts after it; the run exits cleanly
#   EPOCHS / STEPS  must be identical on every machine (see docs/rq2_paper_runbook.md)
#   ARMS      default "off ui rand"
# Logs: results/rq2p_s<SEED>_<arm>.log (appended), per-step CSV results/rq2p_s<SEED>_<arm>_steps.csv
set -uo pipefail
cd "$(dirname "$0")/.."
sed -i 's/\r$//' scripts/*.sh
: "${EPOCHS:?set EPOCHS (see docs/rq2_paper_runbook.md)}" "${STEPS:?set STEPS}"
export SEED="${SEED:-1}" EPOCHS STEPS
RUN_DIR="${RUN_DIR:-$HOME/showui-train/runs}"
TOTAL=$((EPOCHS * STEPS))
if [ -n "${STOP_AT:-}" ]; then export STOP_TS="$(date -d "$STOP_AT" +%s)"; else export STOP_TS=0; fi

latest_ckpt() {  # prints "<global_step> <ckpt_model dir>" of the most advanced checkpoint of an arm, if any
  for d in "$RUN_DIR/rq2p_s${SEED}_$1"/*/ckpt_model; do
    [ -f "$d/latest" ] || continue
    # only resume runs with the same schedule (the LR scheduler state stores the total step count)
    grep -q "\"epochs\": $EPOCHS," "$d/../args.json" && grep -q "\"steps_per_epoch\": $STEPS," "$d/../args.json"       || { echo "skip $d (different EPOCHS/STEPS)" >&2; continue; }
    echo "$(sed 's/global_step//' "$d/latest") $d"
  done | sort -n | tail -1
}

for ARM in ${ARMS:-off ui rand}; do
  read -r STEP CKPT <<<"$(latest_ckpt "$ARM")"
  STEP="${STEP:-0}"
  if [ "$STEP" -ge "$TOTAL" ]; then echo "=== s$SEED $ARM done ($STEP/$TOTAL)"; continue; fi
  if [ "$STOP_TS" != 0 ] && [ "$(date +%s)" -ge "$STOP_TS" ]; then echo "=== stop time reached"; break; fi
  echo "=== s$SEED $ARM start $(date -Is) from step $STEP/$TOTAL ${CKPT:+(resume $CKPT)}"
  RESUME="${CKPT:-}" bash scripts/train_rq2_paper.sh "$ARM" >> "results/rq2p_s${SEED}_${ARM}.log" 2>&1
  echo "=== s$SEED $ARM exit $? $(date -Is) at step $(latest_ckpt "$ARM" | cut -d' ' -f1)/$TOTAL"
  read -r STEP _ <<<"$(latest_ckpt "$ARM")"
  [ "${STEP:-0}" -ge "$TOTAL" ] || break   # stopped early (stop time or error): do not start the next arm
done
