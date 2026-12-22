"""Run ShowUI's official train.py unchanged on one 12GB GPU inside WSL2.

Everything here is a runtime patch; third_party/ShowUI stays at the pinned commit.

  1. Vision attention: blockwise SDPA instead of the dense N x N mask (src/showui_game/patches.py).
  2. Weights: `--model_id showlab/ShowUI-2B` selects ShowUI's model code (UI-graph token selection);
     `--init_weights DIR` decides which checkpoint initialises it (Qwen2-VL-2B-Instruct for RQ2,
     following the author's advice in issue #49). The processor's hard-coded hub id
     "Qwen/Qwen2-VL-2B-Instruct" is redirected to the same local folder.
  3. Optimizer: DeepSpeed's AdamW becomes torch's AdamW ("torch_adam": true), because without a CUDA
     toolkit DeepSpeed cannot JIT-compile FusedAdam. Same update rule.
  4. wandb runs offline; no key is needed.
  5. Single process: RANK/WORLD_SIZE/MASTER_* are set so deepspeed.initialize sets up a 1-GPU NCCL group.
  6. `--seed N` seeds python/numpy/torch (train.py seeds nothing).
  7. `--stats_json PATH` records torch.cuda.max_memory_allocated/reserved and wall time.

Usage (inside WSL):
    python -m showui_game.train_launcher --init_weights /mnt/d/.../Qwen2-VL-2B-Instruct -- <train.py args>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHOWUI_ROOT = ROOT / "third_party" / "ShowUI"


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    ours, train_args = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_weights", required=True, type=Path)
    parser.add_argument("--enable_efficient_sdp", action="store_true",
                        help="keep torch's mem-efficient/flash SDPA kernels on (train.py turns them off)")
    parser.add_argument("--random_select", action="store_true",
                        help="RQ2 control: budget-matched random token selection (see selection.py)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed python/numpy/torch RNGs (train.py sets none; data sampling and crops use them)")
    parser.add_argument("--stats_json", type=Path, default=None,
                        help="write peak torch.cuda.max_memory_allocated/reserved and wall time here at exit")
    opts = parser.parse_args(ours)
    init_weights = str(opts.init_weights.resolve())

    for key, value in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                       "MASTER_PORT": os.environ.get("MASTER_PORT", "29511"), "WANDB_MODE": "offline",
                       "TOKENIZERS_PARALLELISM": "false"}.items():
        os.environ.setdefault(key, value)

    os.chdir(SHOWUI_ROOT)
    sys.path[:0] = [str(SHOWUI_ROOT), str(ROOT / "src")]

    # 1. memory fix
    from showui_game.patches import (patch_qwen2vl_vision_sdpa, patch_showui_labelled_loss,
                                     patch_showui_vision_attention)
    patch_qwen2vl_vision_sdpa()
    print("[launcher] patched:", patch_showui_vision_attention(), flush=True)
    # 1b. LM head + cross-entropy only at labelled positions (same loss and gradients, ~10GB less on long samples)
    patch_showui_labelled_loss()
    print("[launcher] patched: ShowUIForConditionalGeneration.forward (labelled-position loss)", flush=True)

    # 2. local weights for model and processor
    import transformers
    from model.showui import modeling_showui, processing_showui

    def redirect(cls):
        original = cls.from_pretrained.__func__

        def from_pretrained(klass, name, *args, **kwargs):
            if str(name) in ("Qwen/Qwen2-VL-2B-Instruct", "showlab/ShowUI-2B") or str(name).endswith("showlab/ShowUI-2B"):
                print(f"[launcher] {klass.__name__}.from_pretrained({name!r}) -> {init_weights}", flush=True)
                name = init_weights
            return original(klass, name, *args, **kwargs)

        cls.from_pretrained = classmethod(from_pretrained)

    redirect(processing_showui.ShowUIProcessor)
    redirect(modeling_showui.ShowUIForConditionalGeneration)

    if opts.random_select:
        from showui_game.selection import patch_processor_random_selection
        patch_processor_random_selection(processing_showui.ShowUIProcessor)
        print("[launcher] token selection: budget-matched RANDOM (control arm)", flush=True)

    # 3. torch AdamW inside DeepSpeed
    import deepspeed
    original_initialize = deepspeed.initialize

    def initialize(*args, **kwargs):
        config = kwargs.get("config")
        if isinstance(config, dict) and "optimizer" in config:
            config["optimizer"].setdefault("params", {})["torch_adam"] = True
            print("[launcher] deepspeed config:", config, flush=True)
        return original_initialize(*args, **kwargs)

    deepspeed.initialize = initialize

    # 4. wandb offline
    import wandb
    wandb.login = lambda *a, **k: True
    if "--wandb_key" not in " ".join(train_args):
        train_args = ["--wandb_key=offline"] + train_args

    # optional: keep efficient SDPA kernels (train.py disables them for eager/sdpa)
    import torch
    if opts.enable_efficient_sdp:
        torch.backends.cuda.enable_mem_efficient_sdp = lambda *_: None
        torch.backends.cuda.enable_flash_sdp = lambda *_: None

    # 5. single process: train.py calls dist.barrier() before saving. With one rank it synchronises nothing,
    # but its first call lazily builds an NCCL communicator, which ran out of memory on a full 12GB card.
    import torch.distributed as dist
    if os.environ["WORLD_SIZE"] == "1":
        def barrier(*_, **__):
            torch.cuda.empty_cache()
        dist.barrier = barrier

    # 6. reproducibility: one seed for every RNG train.py's data pipeline touches
    if opts.seed is not None:
        transformers.set_seed(opts.seed)  # random, numpy, torch, torch.cuda
        print(f"[launcher] seed {opts.seed}", flush=True)

    print(f"[launcher] transformers {transformers.__version__}, deepspeed {deepspeed.__version__}, "
          f"torch {torch.__version__}", flush=True)
    import time
    import train  # third_party/ShowUI/train.py
    torch.cuda.reset_peak_memory_stats()
    start, status = time.time(), "error"
    try:
        train.main(train_args)
        status = "ok"
    finally:
        # 7. training VRAM as PyTorch sees it: nvidia-smi only shows the caching allocator's reservation,
        # which fills the card for every arm (docs/results_rq2_token_selection.md).
        stats = {"status": status, "seed": opts.seed, "random_select": opts.random_select,
                 "wall_seconds": round(time.time() - start, 1),
                 "max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                 "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                 "train_args": train_args}
        print("[launcher] stats", stats, flush=True)
        if opts.stats_json is not None:
            import json
            opts.stats_json.parent.mkdir(parents=True, exist_ok=True)
            opts.stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
