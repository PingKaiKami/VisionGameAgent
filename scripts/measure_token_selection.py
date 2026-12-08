"""RQ2: how many visual tokens UI-guided selection keeps, with the same processor settings as train_rq2.sh.

    .venv\\Scripts\\python.exe scripts\\measure_token_selection.py [--limit N] [--out results\\rq2_token_counts.json]

For every ShowUI-desktop training screenshot it runs ShowUIProcessor (uigraph_diff=1, uimask_ratio=0.5,
min/max visual tokens 256/1344, training=True) and counts visual tokens before and after selection.
The ui and rand arms keep exactly the same number (rand is budget-matched, see src/showui_game/selection.py);
the off arm keeps all of them. Crop augmentation (crop_min/max) is not applied, so these are full-screenshot counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party" / "ShowUI")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "rq2_token_counts.json")
    args = ap.parse_args()

    from model.showui.processing_showui import ShowUIProcessor
    proc = ShowUIProcessor.from_pretrained(str(ROOT / "models" / "Qwen2-VL-2B-Instruct"),
                                           min_pixels=256 * 28 * 28, max_pixels=1344 * 28 * 28,
                                           uigraph_train=True, uigraph_diff=1, uigraph_rand=False,
                                           uimask_pre=True, uimask_ratio=0.5, uimask_rand=False)
    images = sorted(p for p in (ROOT / "data" / "ShowUI-desktop" / "images").rglob("*")
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if args.limit:
        images = images[: args.limit]
    text = "<|vision_start|><|image_pad|><|vision_end|>"
    rows = []
    for i, path in enumerate(images, 1):
        out = proc(text=[text], images=[Image.open(path).convert("RGB")], return_tensors="pt", training=True)
        pos, sel = out["patch_pos"][0], out["select_mask"][0].bool()
        visual = pos != -1
        n_vis, n_keep = int(visual.sum()), int((sel & visual).sum())
        rows.append({"image": path.name, "visual_tokens": n_vis, "kept": n_keep,
                     "components": int(len(pos[visual].unique()))})
        if i % 10 == 0:
            print(f"[{i}/{len(images)}]", flush=True)

    vis = np.array([r["visual_tokens"] for r in rows]); keep = np.array([r["kept"] for r in rows])
    summary = {"n_images": len(rows), "mean_visual_tokens": float(vis.mean()), "mean_kept": float(keep.mean()),
               "mean_reduction_pct": float(100 * (1 - keep / vis).mean()),
               "total_reduction_pct": float(100 * (1 - keep.sum() / vis.sum())),
               "mean_components": float(np.mean([r["components"] for r in rows]))}
    args.out.write_text(json.dumps({"summary": summary, "per_image": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
