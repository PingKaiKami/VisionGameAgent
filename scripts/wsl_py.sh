#!/usr/bin/env bash
# Run the WSL training venv's python from the project root with the right environment.
#   wsl -e bash /mnt/d/VisionGameAgent/scripts/wsl_py.sh scripts/merge_lora.py ...
cd "$(dirname "$0")/.."
export CUDA_HOME="${CUDA_HOME:-$HOME/showui-train/cuda-stub}"   # DeepSpeed import needs it (stub, see wsl_setup.sh)
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$HOME/showui-train/.venv/bin/python" "$@"
