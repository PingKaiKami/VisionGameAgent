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

Usage (inside WSL):
    python -m showui_game.train_launcher --init_weights /mnt/d/.../Qwen2-VL-2B-Instruct -- <train.py args>
"""
from __future__ import annotations

import argparse
import os
import sys
import time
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
    parser.add_argument("--step_log", type=Path, default=None,
                        help="CSV with one row per micro-step: wall time, peak allocated memory, sequence length")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed python/numpy/torch RNGs (train.py sets none: data sampling, crops, LoRA init)")
    parser.add_argument("--seed_once", action="store_true",
                        help="seed only at start, no per-epoch re-seeding (how the RQ2 v1 seeds 1-4 were trained)")
    parser.add_argument("--stats_json", type=Path, default=None,
                        help="write peak torch.cuda.max_memory_allocated/reserved and wall time here at exit")
    parser.add_argument("--stop_at", type=float, default=0,
                        help="unix time; do not start a new epoch after it (checkpoint of the last epoch is kept)")
    parser.add_argument("--keep_last_ckpt", action="store_true",
                        help="after each checkpoint save, delete older global_step* folders (8.4GB each)")
    parser.add_argument("--dataset_folder", action="append", default=[], metavar="NAME=FOLDER",
                        help="read grounding dataset NAME from data/FOLDER (train.py only accepts the names "
                             "showui-web/showui-desktop/amex; RQ3 uses showui-desktop=Minesweeper)")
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

    if opts.dataset_folder:
        from data import dset_shared_grounding
        for item in opts.dataset_folder:
            name, folder = item.split("=", 1)
            dset_shared_grounding.dataset_mapping[name] = folder
            print(f"[launcher] dataset {name!r} read from data/{folder}", flush=True)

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

    from deepspeed.runtime.engine import DeepSpeedEngine
    run_peak = {"alloc": 0}  # --step_log resets torch's peak counter every micro-step; keep the run's maximum

    # 6. per-micro-step measurements (nvidia-smi only sees the caching allocator's reservation, which fills
    # the card for every arm; max_memory_allocated is what the model actually needed)
    if opts.step_log is not None:
        opts.step_log.parent.mkdir(parents=True, exist_ok=True)
        log = opts.step_log.open("a", encoding="utf-8")
        if log.tell() == 0:
            log.write("micro_step,unix_time,seconds,peak_alloc_mib,seq_len,visual_tokens,kept_visual_tokens\n")
        state = {"n": 0, "t": None, "seq": 0, "vis": 0, "kept": 0}
        # the processor always builds a select_mask; the model only uses it when some layer has selection on
        skip_arg = next((a for a in train_args if a.startswith("--lm_skip_layer")), "")
        selection_on = ",1]" in skip_arg.replace(" ", "")
        original_forward = DeepSpeedEngine.forward
        original_step = DeepSpeedEngine.step

        def forward(self, *args, **kwargs):
            if state["t"] is None:
                torch.cuda.synchronize()
                state["t"] = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
            ids, pos, sel = kwargs.get("input_ids"), kwargs.get("patch_pos"), kwargs.get("select_mask")
            state["seq"] = int(ids.shape[-1]) if ids is not None else 0
            if pos is not None:
                vis = pos[0] != -1
                state["vis"] = int(vis.sum())
                state["kept"] = (int((sel[0].bool() & vis).sum()) if sel is not None and selection_on
                                 else state["vis"])
            return original_forward(self, *args, **kwargs)

        def step(self, *args, **kwargs):
            out = original_step(self, *args, **kwargs)
            torch.cuda.synchronize()
            now = time.perf_counter()
            state["n"] += 1
            log.write(f"{state['n']},{time.time():.1f},{now - state['t']:.3f},"
                      f"{torch.cuda.max_memory_allocated() / 2**20:.0f},{state['seq']},{state['vis']},{state['kept']}\n")
            log.flush()
            state["t"] = now
            run_peak["alloc"] = max(run_peak["alloc"], torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            return out

        DeepSpeedEngine.forward = forward
        DeepSpeedEngine.step = step

    # 7. keep only the newest checkpoint
    if opts.keep_last_ckpt:
        import shutil
        original_save = DeepSpeedEngine.save_checkpoint

        def save_checkpoint(self, save_dir, *args, **kwargs):
            result = original_save(self, save_dir, *args, **kwargs)
            steps = sorted(Path(save_dir).glob("global_step*"), key=lambda p: int(p.name[len("global_step"):]))
            for old in steps[:-1]:
                shutil.rmtree(old, ignore_errors=True)
                print(f"[launcher] removed old checkpoint {old.name}", flush=True)
            return result

        DeepSpeedEngine.save_checkpoint = save_checkpoint

    print(f"[launcher] transformers {transformers.__version__}, deepspeed {deepspeed.__version__}, "
          f"torch {torch.__version__}", flush=True)
    import random
    import numpy as np
    if opts.seed is not None:
        random.seed(opts.seed)
        np.random.seed(opts.seed)
        torch.manual_seed(opts.seed)  # LoRA init
        print(f"[launcher] seed {opts.seed}", flush=True)
    import train  # third_party/ShowUI/train.py

    # 8. interruptible runs: train.py resumes from a DeepSpeed checkpoint at an epoch boundary (--resume DIR).
    # Data sampling is re-seeded per epoch so a resumed run sees the same samples as an uninterrupted one,
    # and --stop_at ends the run cleanly before starting an epoch after that time (the last epoch is saved).
    original_train_epoch = train.train

    def train_epoch(train_loader, model_engine, epoch, *args, **kwargs):
        if opts.stop_at and time.time() >= opts.stop_at:
            print(f"[launcher] stop_at reached before epoch {epoch}; exiting (resume with --resume)", flush=True)
            sys.stdout.flush()
            os._exit(0)
        if opts.seed is not None and not opts.seed_once:
            s = opts.seed * 100003 + epoch
            random.seed(s)
            np.random.seed(s % 2**32)
            torch.manual_seed(s)
        return original_train_epoch(train_loader, model_engine, epoch, *args, **kwargs)

    train.train = train_epoch
    torch.cuda.reset_peak_memory_stats()
    start, status = time.time(), "error"
    try:
        train.main(train_args)
        status = "ok"
    finally:
        # 9. run summary: training VRAM as PyTorch sees it (see 6), wall time and the exact arguments
        peak = max(run_peak["alloc"], torch.cuda.max_memory_allocated())
        stats = {"status": status, "seed": opts.seed, "random_select": opts.random_select,
                 "wall_seconds": round(time.time() - start, 1),
                 "max_memory_allocated_mib": round(peak / 2**20, 1),
                 "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                 "train_args": train_args}
        print("[launcher] stats", stats, flush=True)
        if opts.stats_json is not None:
            import json
            opts.stats_json.parent.mkdir(parents=True, exist_ok=True)
            opts.stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
