#!/usr/bin/env bash
# Download the paper's grounding data (ShowUI-web, AMEX) for the paper-config RQ2 run.
# Web images are streamed straight into tar (no 44GB archive on disk); AMEX parts are resumable.
set -uo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)/data"
HF=https://huggingface.co/datasets
curl -sfL -o "$D/ShowUI-web/metadata/hf_train.json" "$HF/showlab/ShowUI-web/resolve/main/metadata/hf_train.json"
( curl -sfL "$HF/showlab/ShowUI-web/resolve/main/images.tar.gz" | tar -xz -C "$D/ShowUI-web" && echo WEB_DONE ) &
for f in element_anno.zip instruction_anno.zip screenshot.z01 screenshot.z02 screenshot.z03 screenshot.z04 \
         screenshot.z05 screenshot.z06 screenshot.z07 screenshot.z08 screenshot.zip; do
  curl -sfL -C - --retry 5 -o "$D/AMEX-raw/$f" "$HF/Yuxiang007/AMEX/resolve/main/AMEX/$f" || echo "FAIL $f"
done
echo AMEX_DONE
wait
