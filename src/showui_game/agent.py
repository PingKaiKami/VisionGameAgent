"""ShowUI-2B as a click predictor: (screenshot, instruction) -> relative point [x, y] in 0-1.

Same prompt, pixel limits and decoding as the ScreenSpot evaluation (scripts/eval_screenspot.py),
so zero-shot game results are comparable with RQ1.
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1344 * 28 * 28
SYSTEM = (
    "Based on the screenshot of the page, I give a text description and you give its "
    "corresponding location. The coordinate represents a clickable location [x, y] for an "
    "element, which is a relative coordinate on the screenshot, scaled from 0 to 1."
)


def parse_point(text: str):
    try:
        p = ast.literal_eval(text.strip())
        return [float(p[0]), float(p[1])]
    except Exception:
        return None


class ShowUIAgent:
    def __init__(self, model_dir: Path | str = ROOT / "models" / "ShowUI-2B"):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        sys.path.insert(0, str(ROOT / "src"))
        from showui_game.patches import patch_qwen2vl_vision_sdpa

        patch_qwen2vl_vision_sdpa()
        self.torch = torch
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(model_dir, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

    def predict(self, image, instruction: str):
        """Return (point or None, raw text, latency seconds)."""
        from qwen_vl_utils import process_vision_info

        torch = self.torch
        messages = [{"role": "user", "content": [
            {"type": "text", "text": SYSTEM},
            {"type": "image", "image": image, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
            {"type": "text", "text": instruction},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, _ = process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
        torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        raw = self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return parse_point(raw), raw, latency
