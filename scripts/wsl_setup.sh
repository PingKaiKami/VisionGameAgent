#!/usr/bin/env bash
# Build the ShowUI training environment inside WSL2 (no sudo needed).
#   wsl -e bash /mnt/d/VisionGameAgent/scripts/wsl_setup.sh
# The venv lives on the Linux filesystem (~/showui-train/.venv) for speed;
# code, weights and data stay on D: and are read through /mnt/d.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

ENV_DIR="$HOME/showui-train"
PY="$ENV_DIR/.venv/bin/python"
mkdir -p "$ENV_DIR"
[ -x "$PY" ] || uv venv --python 3.11 "$ENV_DIR/.venv"

uv pip install --python "$PY" torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$PY" transformers==4.47.1 accelerate==0.30.1 peft==0.14.0 \
    bitsandbytes==0.45.0 qwen-vl-utils==0.0.8 datasets pillow 'numpy<2.2' \
    opencv-python-headless scikit-image scikit-learn matplotlib Levenshtein tqdm pytest \
    tensorboard ninja packaging psutil py-cpuinfo pydantic hjson wandb \
    'jax[cpu]' ipython
# DeepSpeed's setup.py runs `nvcc -V` even with DS_BUILD_OPS=0, and without sudo there is no CUDA toolkit
# (NVIDIA's pip nvcc wheel ships only ptxas). Nothing is compiled here: we hand the installer a stub that only
# reports the CUDA version torch was built with. Training uses torch's AdamW ("torch_adam": true), so no
# DeepSpeed op is JIT-compiled later either -- if one ever is, the stub makes it fail loudly.
STUB="$ENV_DIR/cuda-stub"
mkdir -p "$STUB/bin"
cat > "$STUB/bin/nvcc" <<'NVCC'
#!/usr/bin/env bash
if [ "${1:-}" = "-V" ] || [ "${1:-}" = "--version" ]; then
  echo "Cuda compilation tools, release 12.4, V12.4.131 (stub: version query only)"; exit 0
fi
echo "cuda-stub nvcc: compilation is not available in this environment" >&2; exit 1
NVCC
chmod +x "$STUB/bin/nvcc"
export CUDA_HOME="$STUB"
DS_VERSION="${DS_VERSION:-0.15.4}"
DS_BUILD_OPS=0 uv pip install --python "$PY" --no-build-isolation "deepspeed==$DS_VERSION"

"$PY" - <<'EOF'
import torch, deepspeed, transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "nccl", torch.distributed.is_nccl_available())
print("deepspeed", deepspeed.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
EOF
