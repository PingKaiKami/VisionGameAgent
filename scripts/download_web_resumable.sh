#!/usr/bin/env bash
# Fallback for download_rq2_data.sh's web part: streaming curl | tar has no resume, and a dropped connection
# leaves a truncated images/ folder ("gzip: unexpected end of file"). This saves the archive with resume and
# retries, then extracts over the partial folder (existing files are kept).
#   bash scripts/download_web_resumable.sh      (inside WSL2; ~44GB in data/ShowUI-web-raw/, deletable afterwards)
set -uo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)/data"
URL=https://huggingface.co/datasets/showlab/ShowUI-web/resolve/main/images.tar.gz
mkdir -p "$D/ShowUI-web-raw"
for i in 1 2 3 4 5 6 7 8 9 10; do
  curl -sfL -C - --retry 5 -o "$D/ShowUI-web-raw/images.tar.gz" "$URL" && break
  echo "curl attempt $i failed, retrying"; sleep 10
done
gzip -t "$D/ShowUI-web-raw/images.tar.gz" || { echo "ARCHIVE_BAD"; exit 1; }
tar -xzf "$D/ShowUI-web-raw/images.tar.gz" -C "$D/ShowUI-web" --skip-old-files && echo WEB_DONE
