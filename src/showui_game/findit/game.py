"""Find-It: a hidden-object game made for RQ3 (replaces Minesweeper, which needs logical reasoning).

A scene holds N objects (shape x color, varied size and rotation) on a background. The game asks for
one target at a time ("Find: red star"); clicking inside the target's box finds it and removes it,
any other click costs a life. A game has 5 targets and 3 lives. Each target's (color, shape) is
unique in the scene, so the instruction names exactly one object.

Difficulty presets change object count, size, rotation, background clutter and how many
"near-miss" distractors share the target's shape or color.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFont

from .shapes import COLORS, SHAPES, object_tile

WIDTH, BAR, SCENE_H = 800, 50, 550
HEIGHT = BAR + SCENE_H
GAP = 6
TARGETS_PER_GAME = 5
LIVES = 3

PRESETS = {
    #            objects  size range  max rotation  background  near-miss distractors per target
    "easy":   dict(n=12, size=(48, 64), rot=0,   bg="plain", near=0),
    "medium": dict(n=24, size=(36, 52), rot=30,  bg="grid",  near=1),
    "hard":   dict(n=40, size=(26, 40), rot=180, bg="clutter", near=2),
}


@dataclass
class Obj:
    id: int
    shape: str
    color: str
    size: int
    angle: int
    x: int
    y: int
    w: int
    h: int

    @property
    def name(self) -> str:
        return f"{self.color} {self.shape}"

    @property
    def box(self) -> tuple[int, int, int, int]:
        """[x0, y0, x1, y1) in image pixels."""
        return self.x, self.y, self.x + self.w, self.y + self.h

    def contains(self, px: float, py: float) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 <= px < x1 and y0 <= py < y1


def _kinds():
    return [(c, s) for c in COLORS for s in SHAPES]


def make_scene(preset: str, seed: int, n_targets: int = TARGETS_PER_GAME, style: str = "default"):
    """Return (objects, target ids, background seed)."""
    cfg = PRESETS[preset]
    rng = random.Random(f"{preset}-{seed}")  # str seeds are hashed with sha512: stable across runs
    targets = rng.sample(_kinds(), n_targets)
    target_set = set(targets)
    kinds = list(targets)
    for c, s in targets:  # near-misses: same shape other colour, same colour other shape
        for _ in range(cfg["near"]):
            kinds.append(rng.choice([(x, s) for x in COLORS if (x, s) not in target_set]))
            kinds.append(rng.choice([(c, x) for x in SHAPES if (c, x) not in target_set]))
    pool = [k for k in _kinds() if k not in target_set]
    while len(kinds) < cfg["n"]:
        kinds.append(rng.choice(pool))
    kinds = [k for k in kinds[: max(cfg["n"], n_targets)]]
    assert all(k not in target_set for k in kinds[n_targets:])

    for _attempt in range(50):
        objs, ok = [], True
        order = list(range(len(kinds)))
        rng.shuffle(order)
        for i in order:
            c, s = kinds[i]
            size = rng.randint(*cfg["size"])
            angle = rng.randint(-cfg["rot"], cfg["rot"]) if cfg["rot"] else 0
            if s == "circle":
                angle = 0
            tile = object_tile(s, c, size, angle, style)
            w, h = tile.size
            for _try in range(300):
                x = rng.randint(GAP, WIDTH - w - GAP)
                y = rng.randint(BAR + GAP, HEIGHT - h - GAP)
                if all(x + w + GAP <= o.x or o.x + o.w + GAP <= x or y + h + GAP <= o.y or o.y + o.h + GAP <= y
                       for o in objs):
                    objs.append(Obj(i, s, c, size, angle, x, y, w, h))
                    break
            else:
                ok = False
                break
        if ok:
            objs.sort(key=lambda o: o.id)
            return objs, list(range(n_targets)), rng.randrange(2**31)
    raise RuntimeError(f"could not place {len(kinds)} objects")


@dataclass
class Game:
    preset: str
    seed: int
    objects: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    bg_seed: int = 0
    found: list = field(default_factory=list)
    lives: int = LIVES
    style: str = "default"

    @classmethod
    def new(cls, preset: str, seed: int, style: str = "default") -> "Game":
        objs, targets, bg_seed = make_scene(preset, seed, style=style)
        return cls(preset, seed, objs, targets, bg_seed, style=style)

    @property
    def visible(self) -> list[Obj]:
        return [o for o in self.objects if o.id not in self.found]

    @property
    def target(self) -> Obj | None:
        left = [t for t in self.targets if t not in self.found]
        return self.objects[left[0]] if left and not self.over else None

    @property
    def won(self) -> bool:
        return len(self.found) == len(self.targets)

    @property
    def over(self) -> bool:
        return self.won or self.lives <= 0

    def click(self, px: float, py: float) -> str:
        """Click at image pixel (px, py). Returns 'hit', 'miss', 'win', 'lose' or 'over'."""
        if self.over:
            return "over"
        t = self.target
        if t.contains(px, py):
            self.found.append(t.id)
            return "win" if self.won else "hit"
        self.lives -= 1
        return "lose" if self.lives <= 0 else "miss"

    def object_at(self, px: float, py: float) -> Obj | None:
        for o in self.visible:
            if o.contains(px, py):
                return o
        return None


# ---- rendering ----------------------------------------------------------------------------------
_FONT = {}


def _font(size):
    if size not in _FONT:
        _FONT[size] = ImageFont.load_default(size=size)
    return _FONT[size]


def _background(preset: str, bg_seed: int, style: str = "default") -> Image.Image:
    base = (236, 234, 224) if style == "default" else (222, 230, 238)
    img = Image.new("RGB", (WIDTH, HEIGHT), base)
    d = ImageDraw.Draw(img)
    kind = PRESETS[preset]["bg"]
    if kind in ("grid", "clutter"):
        for x in range(0, WIDTH, 40):
            d.line([(x, BAR), (x, HEIGHT)], fill=(214, 212, 202))
        for y in range(BAR, HEIGHT, 40):
            d.line([(0, y), (WIDTH, y)], fill=(214, 212, 202))
    if kind == "clutter":  # low-saturation blobs: texture without competing with the saturated objects
        rng = random.Random(bg_seed)
        for _ in range(70):
            g = rng.randint(185, 228)
            col = (g + rng.randint(-8, 8), g + rng.randint(-8, 8), g + rng.randint(-12, 4))
            x, y = rng.randint(-20, WIDTH), rng.randint(BAR, HEIGHT)
            w, h = rng.randint(15, 90), rng.randint(10, 60)
            (d.ellipse if rng.random() < 0.5 else d.rectangle)([x, y, x + w, y + h], fill=col)
    d.rectangle([0, 0, WIDTH, BAR - 1], fill=(48, 52, 64) if style == "default" else (30, 80, 110))
    return img


def render(game: Game) -> Image.Image:
    img = _background(game.preset, game.bg_seed, game.style)
    for o in game.visible:
        tile = object_tile(o.shape, o.color, o.size, o.angle, game.style)
        img.paste(tile, (o.x, o.y), tile)
    d = ImageDraw.Draw(img)
    t = game.target
    left = f"Find: {t.name}" if t else ("You win!" if game.won else "Game over")
    d.text((16, BAR // 2), left, fill=(255, 255, 255), font=_font(22), anchor="lm")
    d.text((WIDTH - 16, BAR // 2), f"Found {len(game.found)}/{len(game.targets)}   Lives {game.lives}",
           fill=(220, 220, 220), font=_font(18), anchor="rm")
    return img


def instruction(obj: Obj) -> str:
    return obj.name
