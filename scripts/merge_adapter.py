"""Merge an adapter written by export_lora_adapter.py back into Qwen2-VL-2B-Instruct (no DeepSpeed run needed).

Same rule and precision as merge_lora.py: W' = (float(W) + alpha / r * B @ A), cast back to bf16.

    python scripts/merge_adapter.py exports/rq2_rand_s2.safetensors checkpoints/rq2_rand_s2
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen2VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
PREFIX, SUFFIX = "base_model.model.", ".lora_A.default.weight"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "models" / "Qwen2-VL-2B-Instruct")
    args = parser.parse_args()

    with safe_open(str(args.adapter), framework="pt") as f:
        meta = f.metadata()
        lora = {k: f.get_tensor(k) for k in f.keys()}
    alpha, r = float(meta["lora_alpha"]), int(meta["lora_r"])

    model = Qwen2VLForConditionalGeneration.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    params = dict(model.named_parameters(remove_duplicate=False))
    merged = 0
    with torch.no_grad():
        for key, a in lora.items():
            if not key.endswith(SUFFIX):
                continue
            b = lora[key.replace(".lora_A.", ".lora_B.")]
            weight = params[key.removeprefix(PREFIX).removesuffix(SUFFIX) + ".weight"]
            weight.copy_((weight.float() + alpha / r * (b.float() @ a.float())).to(weight.dtype))
            merged += 1
    assert merged * 2 == len(lora), f"merged {merged} layers from {len(lora)} tensors"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir, safe_serialization=True)
    for name in ("preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "chat_template.json", "generation_config.json"):
        if (args.base / name).exists():
            shutil.copy(args.base / name, args.out_dir / name)
    (args.out_dir / "merge_info.json").write_text(json.dumps(
        {"adapter": str(args.adapter), "checkpoint": meta["checkpoint"], "lora_r": r, "lora_alpha": alpha,
         "base": str(args.base)}, indent=2))
    print(f"merged {merged} LoRA layers (scale {alpha / r}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
