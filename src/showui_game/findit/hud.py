"""Read Find-It's top bar from a screenshot: the current target name, found count and lives.

The bar uses a known font and a closed vocabulary ("Find: <colour> <shape>", "You win!",
"Game over", "Found k/5   Lives n"), so each candidate phrase is rendered once and the screenshot's
bright-text mask is matched against all of them (fewest differing pixels wins). This is the agent's
only source for the instruction; it works on both art styles because it looks at text pixels only.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .game import BAR, LIVES, TARGETS_PER_GAME, WIDTH, _font
from .shapes import COLORS, SHAPES

SPLIT = 500  # left part: target text; right part: counters
THRESH = 150


@dataclass(frozen=True)
class Hud:
    state: str  # "play", "win" or "over"
    target: str | None
    found: int
    lives: int
    score: float  # mismatched-pixel fraction of the worse of the two matches (0 = exact)


def _mask(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("RGB").crop((0, 0, WIDTH, BAR)), dtype=np.uint8)
    return a.min(axis=2) > THRESH


@lru_cache(maxsize=1)
def _templates():
    def draw(left=None, right=None):
        im = Image.new("RGB", (WIDTH, BAR), (40, 40, 40))
        d = ImageDraw.Draw(im)
        if left is not None:
            d.text((16, BAR // 2), left, fill=(255, 255, 255), font=_font(22), anchor="lm")
        if right is not None:
            d.text((WIDTH - 16, BAR // 2), right, fill=(220, 220, 220), font=_font(18), anchor="rm")
        return _mask(im)

    left = {}
    for c in COLORS:
        for s in SHAPES:
            left[("play", f"{c} {s}")] = draw(left=f"Find: {c} {s}")[:, :SPLIT]
    left[("win", None)] = draw(left="You win!")[:, :SPLIT]
    left[("over", None)] = draw(left="Game over")[:, :SPLIT]
    right = {}
    for k in range(TARGETS_PER_GAME + 1):
        for n in range(LIVES + 1):
            right[(k, n)] = draw(right=f"Found {k}/{TARGETS_PER_GAME}   Lives {n}")[:, SPLIT:]
    return left, right


def _best(mask: np.ndarray, table: dict):
    keys = list(table)
    errs = np.array([np.count_nonzero(mask ^ table[k]) for k in keys])
    i = int(errs.argmin())
    return keys[i], errs[i] / mask.size


def read_hud(img: Image.Image) -> Hud:
    m = _mask(img)
    left, right = _templates()
    (state, target), e1 = _best(m[:, :SPLIT], left)
    (found, lives), e2 = _best(m[:, SPLIT:], right)
    return Hud(state, target, found, lives, max(e1, e2))
