#!/usr/bin/env bash
# Run the three RQ2 arms back to back: wsl -e bash scripts/train_rq2_all.sh
# Logs: results/train_rq2_<arm>.log ; runs: ~/showui-train/runs/rq2_<arm>/<timestamp>/
cd "$(dirname "$0")/.."
sed -i 's/\r$//' scripts/*.sh
for ARM in ${ARMS:-off ui rand}; do
  echo "=== $ARM start $(date -Is)"
  EPOCHS="${EPOCHS:-1}" STEPS="${STEPS:-300}" ACCUM="${ACCUM:-4}" \
    bash scripts/train_rq2.sh "$ARM" > "results/train_rq2_${ARM}.log" 2>&1
  echo "=== $ARM exit $? $(date -Is)"
done
