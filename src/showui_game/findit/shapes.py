"""Procedurally drawn objects for the Find-It game: SHAPES x COLORS, any rotation and size.

Every object is drawn on a transparent tile at 4x resolution and downsampled, so edges are smooth.
All artwork is generated here; no external images.
"""
from __future__ import annotations

import math
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter

SHAPES = ("star", "circle", "square", "triangle", "heart", "diamond", "hexagon", "cross", "moon", "arrow")
COLORS = {
    "red": (220, 40, 40),
    "orange": (245, 140, 20),
    "yellow": (235, 205, 25),
    "green": (40, 160, 60),
    "blue": (40, 90, 220),
    "purple": (140, 60, 190),
    "pink": (240, 110, 180),
    "brown": (130, 80, 40),
}
# "alt" style (test only): other shades of the same colour names, no outline, soft drop shadow.
# The model is never trained on it; it checks whether a learned skill survives a reskin.
COLORS_ALT = {
    "red": (190, 30, 70),
    "orange": (230, 110, 50),
    "yellow": (250, 225, 90),
    "green": (90, 190, 90),
    "blue": (60, 140, 235),
    "purple": (110, 50, 150),
    "pink": (250, 150, 200),
    "brown": (160, 105, 60),
}
SS = 4  # supersampling factor


def _poly(points, s):
    return [(x * s, y * s) for x, y in points]


def _star(n=5, inner=0.42):
    pts = []
    for i in range(2 * n):
        r = 0.5 if i % 2 == 0 else 0.5 * inner
        a = -math.pi / 2 + i * math.pi / n
        pts.append((0.5 + r * math.cos(a), 0.5 + r * math.sin(a)))
    return pts


def _regular(n, start=-math.pi / 2):
    return [(0.5 + 0.5 * math.cos(start + 2 * math.pi * i / n), 0.5 + 0.5 * math.sin(start + 2 * math.pi * i / n))
            for i in range(n)]


def shape_mask(shape: str, size: int) -> Image.Image:
    """White-on-black 'L' mask of an upright shape filling a size x size box (drawn at SS x)."""
    s = size * SS
    m = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(m)
    if shape == "star":
        d.polygon(_poly(_star(), s), fill=255)
    elif shape == "circle":
        d.ellipse([0, 0, s - 1, s - 1], fill=255)
    elif shape == "square":
        d.rectangle([s * 0.1, s * 0.1, s * 0.9, s * 0.9], fill=255)
    elif shape == "triangle":
        d.polygon(_poly([(0.5, 0.02), (0.98, 0.9), (0.02, 0.9)], s), fill=255)
    elif shape == "heart":
        d.ellipse([0, s * 0.08, s * 0.55, s * 0.6], fill=255)
        d.ellipse([s * 0.45, s * 0.08, s, s * 0.6], fill=255)
        d.polygon(_poly([(0.03, 0.42), (0.97, 0.42), (0.5, 0.97)], s), fill=255)
    elif shape == "diamond":
        d.polygon(_poly([(0.5, 0.0), (0.85, 0.5), (0.5, 1.0), (0.15, 0.5)], s), fill=255)
    elif shape == "hexagon":
        d.polygon(_poly(_regular(6, 0), s), fill=255)
    elif shape == "cross":
        a, b = 0.34, 0.66
        d.polygon(_poly([(a, 0), (b, 0), (b, a), (1, a), (1, b), (b, b), (b, 1), (a, 1), (a, b), (0, b), (0, a), (a, a)], s), fill=255)
    elif shape == "moon":
        d.ellipse([0, 0, s - 1, s - 1], fill=255)
        d.ellipse([s * 0.3, -s * 0.05, s * 1.15, s * 0.8], fill=0)
    elif shape == "arrow":
        d.polygon(_poly([(0, 0.36), (0.55, 0.36), (0.55, 0.12), (1, 0.5), (0.55, 0.88), (0.55, 0.64), (0, 0.64)], s), fill=255)
    else:
        raise ValueError(shape)
    return m


@lru_cache(maxsize=4096)
def object_tile(shape: str, color: str, size: int, angle: int, style: str = "default") -> Image.Image:
    """RGBA tile of one object, rotated by `angle` degrees, cropped to its visible pixels."""
    mask = shape_mask(shape, size)
    pad = int(size * SS * 0.25)
    big = Image.new("L", (mask.width + 2 * pad, mask.height + 2 * pad), 0)
    big.paste(mask, (pad, pad))
    big = big.rotate(angle, resample=Image.BICUBIC)
    if style == "alt":
        off = 2 * SS
        shadow = Image.new("L", big.size, 0)
        shadow.paste(big, (off, off))
        shadow = shadow.filter(ImageFilter.GaussianBlur(SS * 1.5)).point(lambda a: a * 0.45)
        tile = Image.new("RGBA", big.size, (60, 60, 60, 0))
        tile.putalpha(shadow)
        tile = Image.composite(Image.new("RGBA", big.size, COLORS_ALT[color] + (255,)), tile, big)
        tile = tile.resize((tile.width // SS, tile.height // SS), Image.LANCZOS)
        bbox = tile.getchannel("A").point(lambda a: 255 if a > 40 else 0).getbbox()
        return tile.crop(bbox)
    # dark outline: dilate the mask and keep the ring
    ring = big.filter(ImageFilter.MaxFilter(2 * SS + 1))
    rgb = COLORS[color]
    dark = tuple(int(v * 0.45) for v in rgb)
    tile = Image.new("RGBA", big.size, dark + (0,))
    tile.putalpha(ring)
    fill = Image.new("RGBA", big.size, rgb + (255,))
    tile = Image.composite(fill, tile, big)
    tile = tile.resize((tile.width // SS, tile.height // SS), Image.LANCZOS)
    bbox = tile.getchannel("A").point(lambda a: 255 if a > 40 else 0).getbbox()
    return tile.crop(bbox)


def tile_mask(tile: Image.Image) -> Image.Image:
    return tile.getchannel("A").point(lambda a: 255 if a > 100 else 0)


def iou(a: Image.Image, b: Image.Image) -> float:
    inter = ImageChops.multiply(a, b).histogram()[255]
    union = ImageChops.lighter(a, b).histogram()[255]
    return inter / union if union else 0.0
