"""Generate RQ3 Minesweeper data in ShowUI's grounding metadata format.

Board states come from games played by the rule solver (50% beginner 9x9/10, 50% intermediate
16x16/40). From each game we keep up to --per-game states that have at least one certainly-safe
hidden cell (solver.deduce). Train and test use disjoint game seeds, so no game appears in both.

  data/Minesweeper/images/{train,test}/<id>.png
  data/Minesweeper/metadata/hf_train_{200,1000,5000}.json   nested subsets, ShowUI format:
      {"img_url", "img_size", "element": [{"instruction", "bbox": [x0,y0,x1,y1] in 0-1, "point"}]}
      one element per safe cell, same instruction; train.py draws one per sample (num_turn=1).
  data/Minesweeper/metadata/test_states.json   test states with everything evaluation needs

    python scripts/gen_minesweeper_data.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from showui_game.minesweeper import Board, render  # noqa: E402
from showui_game.minesweeper.solver import choose, deduce  # noqa: E402

PLAY_INSTRUCTION = "Minesweeper: click a hidden cell that is guaranteed not to be a mine."
TRAIN_SIZES = (200, 1000, 5000)
TRAIN_SEED0, TEST_SEED0 = 0, 1_000_000


def states_from_game(preset: str, seed: int, rng: random.Random, per_game: int):
    b = Board.preset(preset, seed)
    b.reveal(b.rows // 2, b.cols // 2)
    found = []
    while not b.over:
        view = b.view()
        safe, mines = deduce(view)
        if safe:
            found.append((view, sorted(safe), sorted(set(b.mines) - b.revealed), b.n_mines))
        b.reveal(*choose(view, b.n_mines))
    return rng.sample(found, min(per_game, len(found)))


def make_split(split: str, n: int, seed0: int, per_game: int, out_dir: Path):
    rng = random.Random(seed0)
    img_dir = out_dir / "images" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, seed = [], seed0
    while len(rows) < n:
        preset = "beginner" if seed % 2 == 0 else "intermediate"
        for k, (view, safe, mines, n_mines) in enumerate(states_from_game(preset, seed, rng, per_game)):
            if len(rows) == n:
                break
            img, lay = render(view, n_mines)
            sid = f"{split}_{seed}_{k}"
            img.save(img_dir / f"{sid}.png")
            rows.append({
                "id": sid, "img_url": f"{split}/{sid}.png", "img_size": list(img.size),
                "preset": preset, "game_seed": seed, "rows": lay.rows, "cols": lay.cols,
                "cell": lay.cell, "n_mines": n_mines, "view": view, "safe": safe, "mines": mines,
                "element": [{"instruction": PLAY_INSTRUCTION, "bbox": lay.cell_box_norm(r, c),
                             "point": lay.cell_center_norm(r, c)} for r, c in safe],
            })
        seed += 1
    print(f"{split}: {len(rows)} states from {seed - seed0} games", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "data" / "Minesweeper")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--per-game", type=int, default=2)
    args = p.parse_args()
    meta = args.out / "metadata"
    meta.mkdir(parents=True, exist_ok=True)

    train = make_split("train", max(TRAIN_SIZES), TRAIN_SEED0, args.per_game, args.out)
    random.Random(1).shuffle(train)
    keys = ("img_url", "img_size", "element")
    for n in TRAIN_SIZES:  # nested: the 200 set is inside the 1000 set, which is inside the 5000 set
        subset = [{k: r[k] for k in keys} for r in train[:n]]
        (meta / f"hf_train_{n}.json").write_text(json.dumps(subset), "utf-8")
    (meta / "train_states.json").write_text(json.dumps(train), "utf-8")

    test = make_split("test", args.n_test, TEST_SEED0, args.per_game, args.out)
    (meta / "test_states.json").write_text(json.dumps(test), "utf-8")
    assert not {r["game_seed"] for r in train} & {r["game_seed"] for r in test}


if __name__ == "__main__":
    main()
