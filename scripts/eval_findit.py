"""RQ3 evaluation on Find-It: ShowUI (zero-shot or LoRA) vs rule baseline vs random.

Tasks
  step   held-out game states (test_states.json = training art style, --states test_alt_states.json =
         a reskin never trained on). The click is a hit if it lands in the target's box (ScreenSpot
         rule). Misses are split into: an object with the same shape (other colour), same colour
         (other shape), another object, empty background, or unparseable output.
  play   full games (5 targets, 3 lives) from fixed seeds, --games per difficulty per style.
         A wrong click costs a life; the screen does not change after a miss.

Agents: showui (--model-dir), rule (colour segmentation + shape templates on the screenshot),
random (centre of a random visible object: reads the true object list, an upper bound for
a random clicker).

    python scripts/eval_findit.py --agent showui --task step --out results/rq3f_zeroshot_step.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from showui_game.findit import HEIGHT, PRESETS, WIDTH, Game, Obj, instruction, render  # noqa: E402

DATA = ROOT / "data" / "FindIt"
PLAY_SEED0 = 2_000_000
STYLES = ("default", "alt")
OUTCOMES = ("hit", "same_shape", "same_color", "other_object", "background", "unparseable")


def classify(point, target: Obj, objects: list[Obj]) -> str:
    if point is None:
        return "unparseable"
    px, py = point[0] * WIDTH, point[1] * HEIGHT
    if target.contains(px, py):
        return "hit"
    for o in objects:
        if o.id != target.id and o.contains(px, py):
            if o.shape == target.shape:
                return "same_shape"
            if o.color == target.color:
                return "same_color"
            return "other_object"
    return "background"


def summarize(task: str, rows: list[dict]) -> dict:
    s = {"task": task, "n": len(rows)}
    if not rows:
        return s
    if task == "step":
        s["mean_latency_s"] = mean(r["latency_s"] for r in rows)
        c = Counter(r["outcome"] for r in rows)
        s["outcomes"] = {k: c[k] / len(rows) for k in OUTCOMES}
        s["hit_rate"] = s["outcomes"]["hit"]
        for p in PRESETS:
            sub = [r for r in rows if r["preset"] == p]
            if sub:
                s[f"hit_rate_{p}"] = mean(r["outcome"] == "hit" for r in sub)
    else:
        for style in STYLES:
            for p in PRESETS:
                sub = [r for r in rows if r["preset"] == p and r["style"] == style]
                if sub:
                    s[f"{style}/{p}"] = {
                        "games": len(sub),
                        "win_rate": mean(r["won"] for r in sub),
                        "mean_found": mean(r["found"] for r in sub),
                        "click_accuracy": sum(r["hits"] for r in sub) / sum(r["clicks"] for r in sub),
                    }
        lat = [x for r in rows for x in r["latencies"]]
        s["mean_step_latency_s"] = mean(lat) if lat else 0.0
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=("showui", "rule", "random"), required=True)
    p.add_argument("--task", choices=("step", "play"), required=True)
    p.add_argument("--states", default="test_states.json")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "ShowUI-2B")
    p.add_argument("--games", type=int, default=50, help="games per difficulty per style for --task play")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.agent == "showui":
        from showui_game.agent import ShowUIAgent
        model = ShowUIAgent(args.model_dir)
        print(f"model: {args.model_dir}", flush=True)
    rng = random.Random(0)

    def click(image, target: Obj, visible: list[Obj]):
        import time
        if args.agent == "showui":
            return model.predict(image, instruction(target))
        if args.agent == "rule":
            from showui_game.findit.perception import locate
            t0 = time.perf_counter()
            point, _ = locate(image, target.name)
            return point, "", time.perf_counter() - t0
        o = rng.choice(visible)
        x0, y0, x1, y1 = o.box
        return [(x0 + x1) / 2 / WIDTH, (y0 + y1) / 2 / HEIGHT], "", 0.0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if args.out.exists():
        for line in args.out.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r

    from PIL import Image
    with args.out.open("a", encoding="utf-8") as fh:
        if args.task == "step":
            states = json.loads((DATA / "metadata" / args.states).read_text("utf-8"))
            if args.limit:
                states = states[: args.limit]
            todo = [s for s in states if s["id"] not in done]
            print(f"{len(states)} states, {len(todo)} to run", flush=True)
            for i, s in enumerate(todo, 1):
                objs = [Obj(**o) for o in s["objects"]]
                target = next(o for o in objs if o.id == s["target"])
                image = Image.open(DATA / "images" / s["img_url"]).convert("RGB")
                point, raw, lat = click(image, target, objs)
                row = {"id": s["id"], "preset": s["preset"], "style": s["style"], "target": target.name,
                       "pred": point, "output": raw, "latency_s": round(lat, 4),
                       "outcome": classify(point, target, objs)}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[row["id"]] = row
                if i % 100 == 0:
                    print(f"  {i}/{len(todo)}", json.dumps(summarize("step", list(done.values())))[:300], flush=True)
        else:
            games = [(style, preset, PLAY_SEED0 + k) for style in STYLES for preset in PRESETS
                     for k in range(args.games)]
            todo = [g for g in games if f"{g[0]}_{g[1]}_{g[2]}" not in done]
            print(f"{len(games)} games, {len(todo)} to run", flush=True)
            for i, (style, preset, seed) in enumerate(todo, 1):
                g = Game.new(preset, seed, style)
                clicks = hits = 0
                lats = []
                while not g.over:
                    target = g.target
                    point, _, lat = click(render(g), target, g.visible)
                    lats.append(round(lat, 4))
                    clicks += 1
                    res = g.click(point[0] * WIDTH, point[1] * HEIGHT) if point else g.click(-1, -1)
                    hits += res in ("hit", "win")
                row = {"id": f"{style}_{preset}_{seed}", "style": style, "preset": preset, "won": int(g.won),
                       "found": len(g.found), "clicks": clicks, "hits": hits, "latencies": lats}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[row["id"]] = row
                if i % 25 == 0:
                    print(f"  {i}/{len(todo)}", flush=True)

    summary = summarize(args.task, list(done.values()))
    summary.update(agent=args.agent, states=args.states if args.task == "step" else None,
                   model_dir=str(args.model_dir) if args.agent == "showui" else None)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
