"""Generate RQ3 Find-It data in ShowUI's grounding metadata format.

Each sample is one game state: a scene (easy / medium / hard, a third each), 0-4 targets already
found (removed), and the current target named in the top bar. The instruction is the target's name
("red star"); the answer is its box. Train and test use disjoint scene seeds.

  data/FindIt/images/{train,test,test_alt}/<id>.png
  data/FindIt/metadata/hf_train_{200,1000,5000}.json  nested subsets, ShowUI format
  data/FindIt/metadata/test_states.json               600 states, default style (same art as training)
  data/FindIt/metadata/test_alt_states.json           600 states, "alt" style (reskin never trained on)

    .venv\\Scripts\\python.exe scripts\\gen_findit_data.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from showui_game.findit import HEIGHT, PRESETS, WIDTH, Game, instruction, render  # noqa: E402

TRAIN_SIZES = (200, 1000, 5000)
TRAIN_SEED0, TEST_SEED0 = 0, 1_000_000


def norm_box(o):
    x0, y0, x1, y1 = o.box
    return [x0 / WIDTH, y0 / HEIGHT, x1 / WIDTH, y1 / HEIGHT]


def make_split(split: str, n: int, seed0: int, style: str, out_dir: Path):
    rng = random.Random(f"{split}-{seed0}")
    img_dir = out_dir / "images" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    presets = list(PRESETS)
    rows = []
    for k in range(n):
        preset = presets[k % len(presets)]
        seed = seed0 + k
        g = Game.new(preset, seed, style)
        g.found = list(g.targets[: rng.randrange(len(g.targets))])  # 0-4 already found
        t = g.target
        img = render(g)
        sid = f"{split}_{preset}_{seed}"
        img.save(img_dir / f"{sid}.png")
        b = norm_box(t)
        rows.append({
            "id": sid, "img_url": f"{split}/{sid}.png", "img_size": [WIDTH, HEIGHT],
            "preset": preset, "style": style, "seed": seed, "found": g.found, "target": t.id,
            "objects": [asdict(o) for o in g.visible],
            "element": [{"instruction": instruction(t), "bbox": b, "point": [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]}],
        })
    print(f"{split}: {len(rows)} states", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "data" / "FindIt")
    p.add_argument("--n-test", type=int, default=600)
    args = p.parse_args()
    meta = args.out / "metadata"
    meta.mkdir(parents=True, exist_ok=True)

    train = make_split("train", max(TRAIN_SIZES), TRAIN_SEED0, "default", args.out)
    random.Random(1).shuffle(train)
    keys = ("img_url", "img_size", "element")
    for n in TRAIN_SIZES:  # nested: 200 inside 1000 inside 5000
        (meta / f"hf_train_{n}.json").write_text(json.dumps([{k: r[k] for k in keys} for r in train[:n]]), "utf-8")
    (meta / "train_states.json").write_text(json.dumps(train), "utf-8")

    test = make_split("test", args.n_test, TEST_SEED0, "default", args.out)
    alt = make_split("test_alt", args.n_test, TEST_SEED0 + 500_000, "alt", args.out)
    (meta / "test_states.json").write_text(json.dumps(test), "utf-8")
    (meta / "test_alt_states.json").write_text(json.dumps(alt), "utf-8")
    assert not {r["seed"] for r in train} & ({r["seed"] for r in test} | {r["seed"] for r in alt})


if __name__ == "__main__":
    main()
