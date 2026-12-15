"""RQ3 evaluation on Minesweeper: ShowUI (zero-shot or LoRA) vs rule baseline vs random.

Tasks
  step    500 held-out board states (test_states.json), instruction = PLAY_INSTRUCTION.
          The click lands on one of: off-board / unparseable, a revealed cell, a certainly-safe
          hidden cell ("correct"), a mine, or a hidden cell that is safe by luck but not deducible.
  ground  the same 500 images, "click the cell in row r, column c": pure localisation on the grid.
  play    full games from fixed seeds (beginner and intermediate). The first click (board centre)
          is made for every agent, as in the data. A click on an open cell or off the board is an
          invalid move; 3 invalid moves in a row end the game as a loss ("stuck").

Agents: showui (--model-dir), rule (template perception + solver on the screenshot), random
(uniform over hidden cells; it reads the true hidden set, an upper bound for a random clicker).

    python scripts/eval_minesweeper.py --agent showui --task step --out results/rq3_zeroshot_step.jsonl
    python scripts/eval_minesweeper.py --agent rule --task play --out results/rq3_rule_play.jsonl

Rows are appended to the JSONL, so an interrupted run resumes; a .summary.json is written next to it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from gen_minesweeper_data import PLAY_INSTRUCTION  # noqa: E402
from showui_game.minesweeper import HIDDEN, Board, Layout, render  # noqa: E402
from showui_game.minesweeper.perception import read_board  # noqa: E402
from showui_game.minesweeper.solver import choose, deduce  # noqa: E402

DATA = ROOT / "data" / "Minesweeper"
PLAY_SEED0 = 2_000_000
MAX_INVALID = 3


def ground_instruction(r: int, c: int) -> str:
    return (f"Minesweeper: click the cell in row {r + 1}, column {c + 1} of the board "
            f"(rows and columns are counted from 1, starting at the top-left cell).")


class RuleAgent:
    """Reads the board from pixels, then plays the solver's move; returns the cell centre."""

    def __init__(self):
        self.n_mines = None

    def act(self, image, layout: Layout, n_mines: int):
        t0 = time.perf_counter()
        view = read_board(image, layout)
        r, c = choose(view, n_mines)
        return layout.cell_center_norm(r, c), "", time.perf_counter() - t0


class RandomAgent:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act_hidden(self, hidden, layout):
        r, c = self.rng.choice(hidden)
        return layout.cell_center_norm(r, c), "", 0.0


def classify(point, layout: Layout, view, safe, mines) -> str:
    if point is None:
        return "unparseable"
    cell = layout.cell_at(*point)
    if cell is None:
        return "off_board"
    r, c = cell
    if view[r][c] != HIDDEN:
        return "revealed"
    if (r, c) in safe:
        return "safe"
    if (r, c) in mines:
        return "mine"
    return "lucky"  # hidden, not a mine, but not deducible from the visible numbers


def load_done(path: Path):
    if not path.exists():
        return {}
    rows = [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in rows}


def summarize(task: str, rows: list[dict]) -> dict:
    s = {"task": task, "n": len(rows)}
    if not rows:
        return s
    if "latency_s" in rows[0]:
        s["mean_latency_s"] = mean(r["latency_s"] for r in rows)
    if task == "step":
        counts = Counter(r["outcome"] for r in rows)
        s["outcomes"] = {k: counts[k] / len(rows) for k in
                         ("safe", "lucky", "mine", "revealed", "off_board", "unparseable")}
        s["action_accuracy"] = s["outcomes"]["safe"]
        for preset in ("beginner", "intermediate"):
            sub = [r for r in rows if r["preset"] == preset]
            if sub:
                s[f"action_accuracy_{preset}"] = mean(r["outcome"] == "safe" for r in sub)
    elif task == "ground":
        s["hit_rate"] = mean(r["hit"] for r in rows)
        s["unparseable"] = mean(r["pred"] is None for r in rows)
        for preset in ("beginner", "intermediate"):
            sub = [r for r in rows if r["preset"] == preset]
            if sub:
                s[f"hit_rate_{preset}"] = mean(r["hit"] for r in sub)
    else:
        for preset in ("beginner", "intermediate"):
            sub = [r for r in rows if r["preset"] == preset]
            if sub:
                s[preset] = {
                    "games": len(sub),
                    "win_rate": mean(r["result"] == "win" for r in sub),
                    "mine_rate": mean(r["result"] == "mine" for r in sub),
                    "stuck_rate": mean(r["result"] == "stuck" for r in sub),
                    "mean_cleared": mean(r["cleared"] for r in sub),
                    "mean_moves": mean(r["moves"] for r in sub),
                    "invalid_per_move": sum(r["invalid"] for r in sub) / max(1, sum(r["moves"] for r in sub)),
                }
        lat = [x for r in rows for x in r.get("step_latencies", [])]
        if lat:
            s["mean_step_latency_s"] = mean(lat)
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=("showui", "rule", "random"), required=True)
    p.add_argument("--task", choices=("step", "ground", "play"), required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "ShowUI-2B")
    p.add_argument("--games", type=int, default=100, help="games per preset for --task play")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--states", default="test_states.json",
                   help="state file in data/Minesweeper/metadata (train_states.json = fit on training data)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    agent = None
    if args.agent == "showui":
        from showui_game.agent import ShowUIAgent
        agent = ShowUIAgent(args.model_dir)
        print(f"model: {args.model_dir}", flush=True)
    elif args.agent == "rule":
        agent = RuleAgent()
    else:
        agent = RandomAgent(0)

    def click(image, layout, instruction, view, n_mines):
        if args.agent == "showui":
            return agent.predict(image, instruction)
        if args.agent == "rule":
            if instruction == PLAY_INSTRUCTION:
                return agent.act(image, layout, n_mines)
            raise SystemExit("the rule agent only plays; grounding is trivial for it")
        hidden = [(r, c) for r in range(layout.rows) for c in range(layout.cols) if view[r][c] == HIDDEN]
        return agent.act_hidden(hidden, layout)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.out)
    from PIL import Image

    if args.task in ("step", "ground"):
        states = json.loads((DATA / "metadata" / args.states).read_text("utf-8"))
        if args.limit:
            states = states[: args.limit]
        todo = [s for s in states if s["id"] not in done]
        print(f"{len(states)} states, {len(todo)} to run", flush=True)
        with args.out.open("a", encoding="utf-8") as fh:
            for i, s in enumerate(todo, 1):
                layout = Layout(s["rows"], s["cols"], cell=s["cell"])
                image = Image.open(DATA / "images" / s["img_url"]).convert("RGB")
                safe = {tuple(x) for x in s["safe"]}
                mines = {tuple(x) for x in s["mines"]}
                row = {"id": s["id"], "preset": s["preset"]}
                if args.task == "step":
                    point, raw, lat = click(image, layout, PLAY_INSTRUCTION, s["view"], s["n_mines"])
                    row.update(pred=point, output=raw, latency_s=round(lat, 4),
                               outcome=classify(point, layout, s["view"], safe, mines))
                else:
                    rng = random.Random(s["id"])
                    r, c = rng.randrange(s["rows"]), rng.randrange(s["cols"])
                    point, raw, lat = click(image, layout, ground_instruction(r, c), s["view"], s["n_mines"])
                    got = layout.cell_at(*point) if point else None
                    row.update(target=[r, c], pred=point, output=raw, latency_s=round(lat, 4),
                               pred_cell=list(got) if got else None, hit=int(got == (r, c)))
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[s["id"]] = row
                if i % 50 == 0:
                    print(f"  {i}/{len(todo)}", json.dumps(summarize(args.task, list(done.values())))[:300], flush=True)
    else:
        games = [(preset, PLAY_SEED0 + k + (0 if preset == "beginner" else 100_000))
                 for preset in ("beginner", "intermediate") for k in range(args.games)]
        todo = [g for g in games if f"{g[0]}_{g[1]}" not in done]
        print(f"{len(games)} games, {len(todo)} to run", flush=True)
        with args.out.open("a", encoding="utf-8") as fh:
            for i, (preset, seed) in enumerate(todo, 1):
                b = Board.preset(preset, seed)
                b.reveal(b.rows // 2, b.cols // 2)
                moves = invalid = streak = 0
                lats, result = [], None
                while not b.over:
                    view = b.view()
                    image, layout = render(view, b.n_mines)
                    point, _, lat = click(image, layout, PLAY_INSTRUCTION, view, b.n_mines)
                    lats.append(round(lat, 4))
                    moves += 1
                    cell = layout.cell_at(*point) if point else None
                    outcome = b.reveal(*cell) if cell else "invalid"
                    if outcome == "invalid":
                        invalid += 1
                        streak += 1
                        if streak >= MAX_INVALID:
                            result = "stuck"
                            break
                    else:
                        streak = 0
                    if moves >= 2 * b.rows * b.cols:
                        result = "stuck"
                        break
                result = result or ("win" if b.won else "mine")
                safe_total = b.rows * b.cols - b.n_mines
                row = {"id": f"{preset}_{seed}", "preset": preset, "result": result, "moves": moves,
                       "invalid": invalid, "cleared": len(b.revealed) / safe_total, "step_latencies": lats}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[row["id"]] = row
                if i % 10 == 0:
                    print(f"  {i}/{len(todo)}", json.dumps(summarize("play", list(done.values())))[:300], flush=True)

    summary = summarize(args.task, list(done.values()))
    summary.update(agent=args.agent, model_dir=str(args.model_dir) if args.agent == "showui" else None)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
