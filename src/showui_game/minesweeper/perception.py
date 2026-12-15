"""Template perception for the rule baseline (VisionChessAgent-style: calibrated region + templates).

The board geometry (Layout) is given, as a calibrated capture region would be; the cell *contents*
are read only from the screenshot pixels by nearest-template matching. Templates are rendered once
from the same renderer (hidden, 0-8, mine).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from .game import HIDDEN, MINE
from .render import Layout, render

LABELS = [HIDDEN, 0, 1, 2, 3, 4, 5, 6, 7, 8, MINE]


@lru_cache(maxsize=8)
def _templates(cell: int) -> np.ndarray:
    lay = Layout(1, len(LABELS), cell=cell)
    img, _ = render([LABELS], 0, lay)
    arr = np.asarray(img, dtype=np.float32)
    return np.stack([arr[slice(*_ys(lay, 0)), slice(*_xs(lay, i))] for i in range(len(LABELS))])


def _xs(lay, c):
    b = lay.cell_box(0, c)
    return b[0], b[2]


def _ys(lay, r):
    b = lay.cell_box(r, 0)
    return b[1], b[3]


def read_board(image: Image.Image, layout: Layout) -> list[list[int]]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if (arr.shape[1], arr.shape[0]) != layout.size:  # screenshot at another scale: map back to the layout
        arr = np.asarray(image.convert("RGB").resize(layout.size, Image.BILINEAR), dtype=np.float32)
    tmpl = _templates(layout.cell)
    view = []
    for r in range(layout.rows):
        row = []
        for c in range(layout.cols):
            x0, y0, x1, y1 = layout.cell_box(r, c)
            crop = arr[y0:y1, x0:x1]
            err = ((tmpl - crop) ** 2).mean(axis=(1, 2, 3))
            row.append(LABELS[int(err.argmin())])
        view.append(row)
    return view
