"""Sanity-check a DeepSpeed LoRA checkpoint: did the LoRA weights move away from their init?

lora_B starts at zero, so any non-zero lora_B means gradients reached that adapter.
    python scripts/check_lora_ckpt.py <run_dir or .../mp_rank_00_model_states.pt>
"""
import glob
import sys
from pathlib import Path

import torch

target = Path(sys.argv[1])
if target.is_dir():
    target = Path(sorted(glob.glob(str(target / "**" / "mp_rank_00_model_states.pt"), recursive=True))[-1])
state = torch.load(target, map_location="cpu", weights_only=False)["module"]
lora_b = [k for k in state if "lora_B" in k]
moved = [k for k in lora_b if state[k].abs().sum() > 0]
print(f"{target}\n{len(state)} tensors, {len(lora_b)} lora_B, non-zero lora_B: {len(moved)}/{len(lora_b)}")
print("visual adapters:", sum("visual" in k for k in lora_b))
if moved:
    print("example:", moved[0], float(state[moved[0]].abs().mean()))
