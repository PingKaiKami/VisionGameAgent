#!/usr/bin/env bash
# Run the RQ2 arms back to back: wsl -e bash scripts/train_rq2_all.sh
#   ARMS="off ui rand" (default)   SEEDS="1 2" (default: one unseeded run, the original naming)
# Logs: results/train_rq2_<arm>[_s<seed>].log ; runs: ~/showui-train/runs/rq2_<arm>[_s<seed>]/<timestamp>/
cd "$(dirname "$0")/.."
sed -i 's/\r$//' scripts/*.sh
for SEED in ${SEEDS:-none}; do
  [ "$SEED" = none ] && SEED=""
  for ARM in ${ARMS:-off ui rand}; do
    TAG="$ARM${SEED:+_s$SEED}"
    echo "=== $TAG start $(date -Is)"
    SEED="$SEED" EPOCHS="${EPOCHS:-1}" STEPS="${STEPS:-300}" ACCUM="${ACCUM:-4}" \
      bash scripts/train_rq2.sh "$ARM" > "results/train_rq2_${TAG}.log" 2>&1
    echo "=== $TAG exit $? $(date -Is)"
  done
done
