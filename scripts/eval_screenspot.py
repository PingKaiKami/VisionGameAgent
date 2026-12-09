"""Evaluate ShowUI-2B on ScreenSpot (RQ1 baseline).

Mirrors third_party/ShowUI/main/eval_screenspot.py:
  * prompt   = _SCREENSPOT_SYSTEM + ' ' + _SYSTEM_point, image, task   (data/template/screenspot.py)
  * pixels   = min 256*28*28, max 1344*28*28                            (TRAIN.md / run.sh)
  * decoding = greedy, max_new_tokens=128
  * metric   = point inside [x, y, x+w, y+h] / img_size; unparseable output counts as a miss
  * "Avg"    = mean of the six split x data_type success rates (what the paper reports)

Results are appended to a JSONL file one line per sample, so an interrupted run resumes where it stopped.

    python scripts/eval_screenspot.py --out results/screenspot_showui2b.jsonl [--limit 30]
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ScreenSpot"
MODEL_DIR = ROOT / "models" / "ShowUI-2B"
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1344 * 28 * 28
SYSTEM = (
    "Based on the screenshot of the page, I give a text description and you give its "
    "corresponding location. The coordinate represents a clickable location [x, y] for an "
    "element, which is a relative coordinate on the screenshot, scaled from 0 to 1."
)
SPLITS = ("mobile", "desktop", "web")
TYPES = ("text", "icon")


def key(sample: dict) -> tuple[str, str]:
    # ScreenSpot ids repeat across splits (screenspot_0 exists in mobile, desktop and web).
    return sample["split"], sample["id"]


def point_in_bbox(point, bbox, img_size) -> bool:
    x, y, w, h = bbox
    img_w, img_h = img_size
    return x / img_w <= point[0] <= (x + w) / img_w and y / img_h <= point[1] <= (y + h) / img_h


def score(output: str, sample: dict) -> tuple[list | None, int]:
    try:
        point = ast.literal_eval(output.strip())
        point = [float(point[0]), float(point[1])]
    except Exception:
        return None, 0
    return point, int(point_in_bbox(point, sample["bbox"], sample["img_size"]))


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["split"], r["data_type"])].append(r["acc"])
    table = {f"{s}/{t}": sum(groups[(s, t)]) / len(groups[(s, t)])
             for s in SPLITS for t in TYPES if groups[(s, t)]}
    return {
        "n": len(rows),
        "per_group": table,
        "avg_of_groups": sum(table.values()) / len(table) if table else 0.0,
        "micro_acc": sum(r["acc"] for r in rows) / len(rows) if rows else 0.0,
        "parse_failures": sum(r["pred"] is None for r in rows),
        "mean_latency_s": sum(r["latency_s"] for r in rows) / len(rows) if rows else 0.0,
    }


def print_summary(summary: dict) -> None:
    print(f"\nn={summary['n']}  parse_failures={summary['parse_failures']}  "
          f"mean_latency={summary['mean_latency_s']:.2f}s")
    print(" | ".join(f"{k} {v * 100:.1f}" for k, v in summary["per_group"].items()))
    print(f"Avg (of groups) {summary['avg_of_groups'] * 100:.2f}   micro {summary['micro_acc'] * 100:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "screenspot_showui2b.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N samples (0 = all)")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--select", choices=("off", "ui", "rand"), default="off",
                        help="test-time visual-token selection (paper Tab. g 'Test-time'): off = plain "
                             "Qwen2-VL forward; ui = UI-graph selection; rand = same budget, random tokens")
    parser.add_argument("--ratio", type=float, default=0.5, help="fraction of tokens skipped per UI component")
    parser.add_argument("--layers", choices=("cross", "all"), default="cross",
                        help="decoder layers that apply selection: cross = every other layer (paper), all = 28")
    args = parser.parse_args()

    samples = json.loads((DATA_DIR / "metadata" / "hf_test_full.json").read_text("utf-8"))
    if args.limit:
        # Stride through the file so a small run still covers every split and type.
        step = max(1, len(samples) // args.limit)
        samples = samples[::step][: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if args.out.exists():
        for line in args.out.read_text("utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[(row["split"], row["id"])] = row
    todo = [s for s in samples if key(s) not in done]
    print(f"{len(samples)} samples, {len(done)} already in {args.out.name}, {len(todo)} to run", flush=True)

    if todo and not args.summary_only:
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        sys.path.insert(0, str(ROOT / "src"))
        from showui_game.patches import patch_qwen2vl_vision_sdpa

        patch_qwen2vl_vision_sdpa()
        torch.manual_seed(0)
        rand_gen = None
        if args.select == "off":
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
            ).eval()
            processor = AutoProcessor.from_pretrained(args.model_dir, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        else:
            # ShowUI's own model/processor: the processor builds the UI graph and a select_mask, the model's
            # selected decoder layers run only on the kept tokens during prefill (see modeling_showui.py).
            sys.path.insert(0, str(ROOT / "third_party" / "ShowUI"))
            from model.showui.modeling_showui import ShowUIForConditionalGeneration
            from model.showui.processing_showui import ShowUIProcessor
            from model.utils import parse_layer_type
            from showui_game.patches import patch_showui_vision_attention
            from showui_game.selection import ALL_LAYERS, CROSS_LAYERS

            patch_showui_vision_attention()
            layers = CROSS_LAYERS if args.layers == "cross" else ALL_LAYERS
            model = ShowUIForConditionalGeneration.from_pretrained(
                args.model_dir, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
                lm_skip_layer=parse_layer_type(layers, 28), lm_skip_ratio=args.ratio,
            ).eval()
            processor = ShowUIProcessor.from_pretrained(
                args.model_dir, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
                uigraph_train=True, uigraph_test=True, uigraph_diff=1, uimask_pre=True, uimask_ratio=args.ratio,
            )
            if args.select == "rand":
                from showui_game.selection import random_budget_mask
                rand_gen = torch.Generator().manual_seed(0)
        print(f"model: {args.model_dir}  select={args.select} ratio={args.ratio} layers={args.layers}", flush=True)
        torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        with args.out.open("a", encoding="utf-8") as fh:
            for i, sample in enumerate(todo, 1):
                image_path = DATA_DIR / "images" / sample["img_url"]
                messages = [{"role": "user", "content": [
                    {"type": "text", "text": SYSTEM},
                    {"type": "image", "image": str(image_path),
                     "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
                    {"type": "text", "text": sample["task"]},
                ]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, _ = process_vision_info(messages)
                inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt")
                kept = None
                if "select_mask" in inputs:
                    if rand_gen is not None:
                        inputs["select_mask"] = random_budget_mask(
                            inputs["select_mask"][0], inputs["patch_pos"][0], rand_gen).unsqueeze(0)
                    vis = inputs["patch_pos"][0] != -1
                    kept = int((inputs["select_mask"][0].bool() & vis).sum())
                inputs = inputs.to("cuda")

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    generated = model.generate(**inputs, max_new_tokens=128, do_sample=False)
                torch.cuda.synchronize()
                latency = time.perf_counter() - t0

                output = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                                skip_special_tokens=True)[0]
                pred, acc = score(output, sample)
                row = {
                    "id": sample["id"], "split": sample["split"], "data_type": sample["data_type"],
                    "task": sample["task"], "img_url": sample["img_url"], "img_size": sample["img_size"],
                    "bbox": sample["bbox"], "output": output, "pred": pred, "acc": acc,
                    "latency_s": round(latency, 4),
                    "visual_tokens": int(inputs.image_grid_thw.prod()) // 4,
                }
                if kept is not None:
                    row["kept_visual_tokens"] = kept
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                done[key(sample)] = row

                if i % 25 == 0 or i == len(todo):
                    elapsed = time.perf_counter() - started
                    running = [done[key(s)] for s in samples if key(s) in done]
                    print(f"[{i}/{len(todo)}] acc so far {sum(r['acc'] for r in running) / len(running):.3f}  "
                          f"elapsed {elapsed / 60:.1f}min  eta {elapsed / i * (len(todo) - i) / 60:.1f}min  "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)

    rows = [done[key(s)] for s in samples if key(s) in done]
    summary = summarize(rows)
    print_summary(summary)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), "utf-8")


if __name__ == "__main__":
    main()
