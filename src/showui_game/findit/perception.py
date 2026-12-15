"""Rule baseline for Find-It: classical vision, calibrated to this game's palette and shape set.

  1. keep the pixels close to the target's colour (the palette is known),
  2. split them into connected components,
  3. classify each component's shape by mask IoU against upright templates of every shape at
     every 10 degrees (resized to the component's box), and
  4. click the centre of the component that looks most like the target shape.

It reads only the screenshot pixels and the instruction text; it knows the palette and the shape
templates, the way a hand-built bot is calibrated to one game.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image
from scipy import ndimage

from .game import BAR
from .shapes import COLORS, SHAPES, shape_mask

COLOR_TOL = 40
MIN_AREA = 25
TEMPLATE = 48


@lru_cache(maxsize=1024)
def _template(shape: str, angle: int) -> Image.Image:
    m = shape_mask(shape, TEMPLATE)
    pad = m.width // 4
    big = Image.new("L", (m.width + 2 * pad, m.height + 2 * pad), 0)
    big.paste(m, (pad, pad))
    big = big.rotate(angle, resample=Image.BICUBIC).point(lambda a: 255 if a > 127 else 0)
    return big.crop(big.getbbox())


def _shape_scores(comp: np.ndarray) -> dict[str, float]:
    h, w = comp.shape
    target = comp.astype(bool)
    best = {}
    for s in SHAPES:
        score = 0.0
        for angle in range(0, 360, 10):
            t = np.asarray(_template(s, angle).resize((w, h), Image.NEAREST)) > 0
            inter = np.logical_and(t, target).sum()
            union = np.logical_or(t, target).sum()
            score = max(score, inter / union if union else 0.0)
        best[s] = score
    return best


def locate(image: Image.Image, name: str):
    """Return ((x, y) in 0-1 of the full image, debug dict) for the object called `name`, or (None, dbg)."""
    color, shape = name.split(" ", 1)
    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    W, H = image.size
    scene = arr[BAR:]
    dist = np.abs(scene - np.array(COLORS[color], dtype=np.int16)).max(axis=2)
    mask = dist <= COLOR_TOL
    labels, n = ndimage.label(mask)
    best, dbg = None, []
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        comp = labels[sl] == i
        if comp.sum() < MIN_AREA:
            continue
        scores = _shape_scores(comp)
        guess = max(scores, key=scores.get)
        ys, xs = sl
        cx, cy = (xs.start + xs.stop) / 2, BAR + (ys.start + ys.stop) / 2
        key = (guess == shape, scores[shape])
        dbg.append({"center": (cx, cy), "guess": guess, "score": round(scores[shape], 3)})
        if best is None or key > best[0]:
            best = (key, (cx / W, cy / H))
    return (best[1] if best else None), dbg
