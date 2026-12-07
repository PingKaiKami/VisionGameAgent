"""Smoke test: load ShowUI-2B on the GPU and ground one query on a ScreenSpot image.

Follows third_party/ShowUI/QUICK_START.md (Qwen2VLForConditionalGeneration + official prompt).
Reports the predicted point, whether it falls inside the ground-truth bbox, latency and peak VRAM.
"""
from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from showui_game.patches import patch_qwen2vl_vision_sdpa  # noqa: E402

patch_qwen2vl_vision_sdpa()
MODEL_DIR = ROOT / "models" / "ShowUI-2B"
DATA_DIR = ROOT / "data" / "ScreenSpot"

MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1344 * 28 * 28
SYSTEM = (
    "Based on the screenshot of the page, I give a text description and you give its "
    "corresponding location. The coordinate represents a clickable location [x, y] for an "
    "element, which is a relative coordinate on the screenshot, scaled from 0 to 1."
)


def main(num_samples: int = 5) -> None:
    start = time.perf_counter()
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    print(f"model loaded in {time.perf_counter() - start:.1f}s; dtype={model.dtype}; "
          f"attn={model.config._attn_implementation}; "
          f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    processor = AutoProcessor.from_pretrained(
        MODEL_DIR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    samples = json.loads((DATA_DIR / "metadata" / "hf_test_full.json").read_text("utf-8"))
    # One sample per split so the smoke test touches desktop, mobile and web.
    picked = []
    for split in ("desktop", "mobile", "web"):
        picked += [s for s in samples if s["split"] == split][: max(1, num_samples // 3)]

    torch.cuda.reset_peak_memory_stats()
    hits = 0
    for sample in picked:
        image_path = DATA_DIR / "images" / sample["img_url"]
        width, height = Image.open(image_path).size
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": SYSTEM},
                {"type": "image", "image": str(image_path),
                 "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
                {"type": "text", "text": sample["task"]},
            ],
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to("cuda")

        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()
        latency = time.perf_counter() - start

        trimmed = generated[:, inputs.input_ids.shape[1]:]
        output = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        point = ast.literal_eval(output)

        # Ground-truth bbox is [x, y, w, h] in pixels of img_size (same rule as eval_screenspot.py).
        img_w, img_h = sample["img_size"]
        x, y, w, h = sample["bbox"]
        inside = x / img_w <= point[0] <= (x + w) / img_w and y / img_h <= point[1] <= (y + h) / img_h
        hits += inside
        print(f"[{sample['split']:7s}] {sample['task'][:40]!r:44s} -> {output:14s} "
              f"inside={inside}  latency={latency:.2f}s  image={width}x{height} "
              f"visual_tokens={int(inputs.image_grid_thw.prod()) // 4}  "
              f"peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)

    print(f"hits {hits}/{len(picked)}; peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
