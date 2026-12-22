"""Export only the LoRA tensors of a ShowUI DeepSpeed run, for sharing (e.g. as a GitHub Release asset).

The run's ckpt_model also holds the frozen base weights and optimizer state (~8.6 GB); the adapter is the
part that training changed. Rebuild the merged model with merge_lora.py's rule:
    W' = W + (lora_alpha / lora_r) * B @ A,  W from Qwen2-VL-2B-Instruct.

    python scripts/export_lora_adapter.py <run_dir> <out.safetensors>
Writes <out.safetensors> (keys as in the checkpoint, e.g. base_model.model.<name>.lora_A.default.weight) and
metadata: lora_r, lora_alpha, checkpoint step, and the run's args.json.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    run_args = json.loads((args.run_dir / "args.json").read_text())
    ckpt = sorted(glob.glob(str(args.run_dir / "ckpt_model" / "global_step*" / "mp_rank_00_model_states.pt")),
                  key=lambda p: int(Path(p).parent.name.removeprefix("global_step")))[-1]
    module_state = torch.load(ckpt, map_location="cpu", weights_only=False)["module"]
    lora = {k: v.contiguous() for k, v in module_state.items() if ".lora_A." in k or ".lora_B." in k}
    assert lora, "no LoRA tensors in checkpoint"
    meta = {"lora_r": str(run_args["lora_r"]), "lora_alpha": str(run_args["lora_alpha"]),
            "checkpoint": Path(ckpt).parent.name, "run_args": json.dumps(run_args)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(lora, str(args.out), metadata=meta)
    size = sum(v.numel() * v.element_size() for v in lora.values())
    print(f"{len(lora)} tensors, {size / 2**20:.1f} MiB -> {args.out}")


if __name__ == "__main__":
    main()
