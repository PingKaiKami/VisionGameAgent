"""Draw a Minesweeper board as a screenshot-like image, with exact pixel boxes for every cell.

Same renderer for training data, offline evaluation and (later) the RQ4 game window, so the
pixels the model sees in deployment match the training images.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .game import HIDDEN, MINE

BG = (192, 192, 192)
HIDDEN_FILL = (189, 189, 189)
LIGHT = (255, 255, 255)
SHADOW = (123, 123, 123)
OPEN_FILL = (214, 214, 214)
GRID = (150, 150, 150)
EXPLODED = (230, 40, 40)
DIGIT = {1: (0, 0, 255), 2: (0, 123, 0), 3: (255, 0, 0), 4: (0, 0, 123),
         5: (123, 0, 0), 6: (0, 123, 123), 7: (0, 0, 0), 8: (123, 123, 123)}


@lru_cache(maxsize=8)
def _font(size: int):
    return ImageFont.load_default(size=size)  # bundled with Pillow >= 10.1: identical on Windows and WSL


@dataclass(frozen=True)
class Layout:
    rows: int
    cols: int
    cell: int = 32
    margin: int = 12
    header: int = 44

    @property
    def size(self) -> tuple[int, int]:
        return (2 * self.margin + self.cols * self.cell,
                self.header + 2 * self.margin + self.rows * self.cell)

    @property
    def origin(self) -> tuple[int, int]:
        return self.margin, self.header + self.margin

    def cell_box(self, r: int, c: int) -> tuple[int, int, int, int]:
        """Pixel box [x0, y0, x1, y1) of cell (r, c)."""
        x0, y0 = self.origin
        return x0 + c * self.cell, y0 + r * self.cell, x0 + (c + 1) * self.cell, y0 + (r + 1) * self.cell

    def cell_box_norm(self, r: int, c: int) -> list[float]:
        w, h = self.size
        x0, y0, x1, y1 = self.cell_box(r, c)
        return [x0 / w, y0 / h, x1 / w, y1 / h]

    def cell_center_norm(self, r: int, c: int) -> list[float]:
        b = self.cell_box_norm(r, c)
        return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]

    def cell_at(self, x: float, y: float, normalized: bool = True) -> tuple[int, int] | None:
        """Cell under a point, or None if the point is off the board."""
        if normalized:
            w, h = self.size
            x, y = x * w, y * h
        x0, y0 = self.origin
        c, r = int((x - x0) // self.cell), int((y - y0) // self.cell)
        if 0 <= r < self.rows and 0 <= c < self.cols and x >= x0 and y >= y0:
            return r, c
        return None


def render(view, n_mines: int, layout: Layout | None = None, exploded=None) -> tuple[Image.Image, Layout]:
    rows, cols = len(view), len(view[0])
    layout = layout or Layout(rows, cols)
    img = Image.new("RGB", layout.size, BG)
    d = ImageDraw.Draw(img)
    hidden = sum(v == HIDDEN for row in view for v in row)
    d.text((layout.margin, 12), f"Minesweeper   Mines: {n_mines}   Hidden: {hidden}", fill=(0, 0, 0), font=_font(16))

    s = layout.cell
    for r in range(rows):
        for c in range(cols):
            x0, y0, x1, y1 = layout.cell_box(r, c)
            v = view[r][c]
            if v == HIDDEN:
                d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=HIDDEN_FILL)
                b = max(2, s // 10)
                d.polygon([(x0, y0), (x1 - 1, y0), (x1 - 1 - b, y0 + b), (x0 + b, y0 + b), (x0 + b, y1 - 1 - b), (x0, y1 - 1)], fill=LIGHT)
                d.polygon([(x1 - 1, y1 - 1), (x0, y1 - 1), (x0 + b, y1 - 1 - b), (x1 - 1 - b, y1 - 1 - b), (x1 - 1 - b, y0 + b), (x1 - 1, y0)], fill=SHADOW)
            else:
                fill = EXPLODED if exploded == (r, c) else OPEN_FILL
                d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill, outline=GRID)
                if v == MINE:
                    m = s // 4
                    d.ellipse([x0 + m, y0 + m, x1 - 1 - m, y1 - 1 - m], fill=(0, 0, 0))
                elif v > 0:
                    d.text(((x0 + x1) / 2, (y0 + y1) / 2), str(v), fill=DIGIT[v], font=_font(int(s * 0.7)), anchor="mm")
    return img, layout
