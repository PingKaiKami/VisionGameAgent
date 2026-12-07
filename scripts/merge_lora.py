"""Merge a ShowUI DeepSpeed LoRA checkpoint into a plain Qwen2-VL HF model folder.

The DeepSpeed module state holds every tensor of the PEFT-wrapped model:
  base_model.model.<name>.base_layer.weight, ...lora_A.default.weight, ...lora_B.default.weight, ...
Merged weight = W + (alpha / r) * B @ A  (peft's default, non-rsLoRA scaling).
alpha and r are read from the run's args.json, so the merge cannot silently use other values.

    python scripts/merge_lora.py <run_dir> <out_dir> [--base models/Qwen2-VL-2B-Instruct]
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import torch
from transformers import Qwen2VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]


def merge_state(module_state: dict, alpha: float, r: int) -> dict:
    scale = alpha / r
    merged, n_merged = {}, 0
    for key, value in module_state.items():
        if ".lora_A." in key or ".lora_B." in key:
            continue
        name = key.removeprefix("base_model.model.")
        if ".base_layer." in name:
            prefix = key.split(".base_layer.")[0]
            name = name.replace(".base_layer.", ".")
            if name.endswith(".weight"):
                a = module_state[f"{prefix}.lora_A.default.weight"].float()
                b = module_state[f"{prefix}.lora_B.default.weight"].float()
                value = (value.float() + scale * (b @ a)).to(value.dtype)
                n_merged += 1
        merged[name] = value
    print(f"merged {n_merged} LoRA layers (scale {scale})")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "models" / "Qwen2-VL-2B-Instruct")
    args = parser.parse_args()

    run_args = json.loads((args.run_dir / "args.json").read_text())
    ckpt = sorted(glob.glob(str(args.run_dir / "ckpt_model" / "global_step*" / "mp_rank_00_model_states.pt")),
                  key=lambda p: int(Path(p).parent.name.removeprefix("global_step")))[-1]
    print("checkpoint:", ckpt)
    module_state = torch.load(ckpt, map_location="cpu", weights_only=False)["module"]
    state = merge_state(module_state, run_args["lora_alpha"], run_args["lora_r"])

    model = Qwen2VLForConditionalGeneration.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # lm_head is tied/unchanged in some checkpoints; anything else missing is an error.
    missing = [k for k in missing if k != "lm_head.weight"]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir, safe_serialization=True)
    for f in ("preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
              "merges.txt", "chat_template.json", "generation_config.json"):
        if (args.base / f).exists():
            shutil.copy(args.base / f, args.out_dir / f)
    (args.out_dir / "merge_info.json").write_text(json.dumps(
        {"run_dir": str(args.run_dir), "checkpoint": ckpt, "lora_r": run_args["lora_r"],
         "lora_alpha": run_args["lora_alpha"], "base": str(args.base)}, indent=2))
    print("saved", args.out_dir)


if __name__ == "__main__":
    main()
