"""RQ4: play Find-It in a real desktop window through screen capture and the real mouse.

The game runs in its own process (showui_game.findit.window_app). The agent loop only:
  1. captures the game window's client area from the screen (mss),
  2. reads the target name from the top bar (findit.hud, template matching),
  3. predicts a click (ShowUI or the rule baseline),
  4. maps the relative point to screen pixels and clicks through the safety guard
     (foreground window = game, point inside the safety box, corner abort, user-moved-mouse abort),
  5. with --verify on: waits until the bar shows the result of the click, classifies it as
     hit / miss / no effect, retries a click that had no effect, and grey-masks spots that already
     missed for this target before asking the model again.

The harness starts games over the window's stdin and scores them from the window's own event log;
the agent never reads that log.

    python scripts/rq4_findit_live.py --mode calibrate --live
    python scripts/rq4_findit_live.py --mode dryrun --agent showui --model-dir checkpoints/rq3f_n5000
    python scripts/rq4_findit_live.py --mode play --live --agent showui --model-dir checkpoints/rq3f_n5000 \
        --conditions off:0-0,on:0-0,off:300-900,on:300-900 --games 10 --out results/rq4_lora5000
Move the mouse into any screen corner to abort a live run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import ImageChops, ImageDraw  # noqa: E402

from showui_game.deploy.capture import ScreenCapture  # noqa: E402
from showui_game.deploy.input_controller import InputController  # noqa: E402
from showui_game.deploy.safety import SafetyError, SafetyGuard  # noqa: E402
from showui_game.deploy.win import client_region, find_window, get_foreground_window  # noqa: E402
from showui_game.findit import HEIGHT, PRESETS, WIDTH, Game  # noqa: E402
from showui_game.findit.hud import read_hud  # noqa: E402
from showui_game.findit.window_app import TITLE  # noqa: E402

SEED0 = 3_000_000
MASK_R = 16          # px radius of the grey disk painted over a spot that already missed
SETTLE_TIMEOUT = 2.5  # s to wait for the bar to show a click's result
MAX_STEPS = 20        # per game


# ---- game window process ------------------------------------------------------------------------
class GameWindow:
    def __init__(self, log: Path, x: int = 120, y: int = 120):
        self.log = log
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "showui_game.findit.window_app", "--log", str(log), "--x", str(x), "--y", str(y)],
            stdin=subprocess.PIPE, text=True, cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
        t0 = time.time()
        while time.time() - t0 < 30:
            if any(e["event"] == "ready" for e in self.events()):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("game window did not start")
        self.hwnd = find_window(TITLE)
        if not self.hwnd:
            raise RuntimeError("game window not found")

    def events(self):
        out = []
        for line in self.log.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    def send(self, **cmd):
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()

    def new_game(self, gid, preset, seed, style, transition):
        self.send(cmd="new", id=gid, preset=preset, seed=seed, style=style, transition_ms=list(transition))
        t0 = time.time()
        while time.time() - t0 < 10:
            if any(e["event"] == "new" and e["game"] == gid for e in self.events()):
                time.sleep(0.15)  # let Tk paint
                return
            time.sleep(0.05)
        raise RuntimeError(f"game {gid} did not start")

    def close(self):
        try:
            self.send(cmd="quit")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def ensure_foreground(hwnd, wait=10.0):
    import ctypes

    u = ctypes.windll.user32
    t0 = time.time()
    while time.time() - t0 < wait:
        if get_foreground_window().handle == hwnd:
            return True
        # Windows only lets the foreground thread hand over focus: attach to its input queue first
        fg_thread = u.GetWindowThreadProcessId(u.GetForegroundWindow(), None)
        me = ctypes.windll.kernel32.GetCurrentThreadId()
        attached = fg_thread and fg_thread != me and u.AttachThreadInput(me, fg_thread, True)
        u.BringWindowToTop(hwnd)
        u.SetForegroundWindow(hwnd)
        if attached:
            u.AttachThreadInput(me, fg_thread, False)
        time.sleep(0.3)
    return False


# ---- agents -------------------------------------------------------------------------------------
class ShowUIPolicy:
    def __init__(self, model_dir):
        from showui_game.agent import ShowUIAgent

        self.agent = ShowUIAgent(model_dir)

    def __call__(self, img, name):
        p, raw, _ = self.agent.predict(img, name)
        return p, raw


class RulePolicy:
    def __call__(self, img, name):
        from showui_game.findit.perception import locate

        p, _ = locate(img, name)
        return (None if p is None else [p[0], p[1]]), ""  # locate() already returns 0-1


def mask_failed(img, failed):
    if not failed:
        return img
    img = img.copy()
    d = ImageDraw.Draw(img)
    for x, y in failed:
        d.ellipse([x - MASK_R, y - MASK_R, x + MASK_R, y + MASK_R], fill=(128, 128, 128))
    return img


EDGE = 8  # Windows 11 rounds the window's bottom corners; what shows through them (e.g. an animated
          # wallpaper) is not the game, so the stability check ignores an 8 px border


def same(a, b):
    box = (EDGE, 0, WIDTH - EDGE, HEIGHT - EDGE)
    return ImageChops.difference(a.crop(box), b.crop(box)).getbbox() is None


# ---- one game -----------------------------------------------------------------------------------
def play_game(policy, cap, ctl, safety, hwnd, verify: bool, live: bool):
    steps, failed, last_target = [], [], None
    for k in range(MAX_STEPS):
        rec = {"step": k}
        t0 = time.perf_counter()
        region = client_region(hwnd)
        img = cap.grab(region)
        rec["capture_s"] = time.perf_counter() - t0
        if img.size != (WIDTH, HEIGHT):
            raise RuntimeError(f"captured {img.size}, expected {(WIDTH, HEIGHT)} (DPI scaling?)")
        t1 = time.perf_counter()
        hud = read_hud(img)
        rec["hud_s"] = time.perf_counter() - t1
        rec["hud"] = [hud.state, hud.target, hud.found, hud.lives, round(hud.score, 4)]
        if hud.state != "play":
            break
        if hud.target != last_target:
            failed, last_target = [], hud.target
        t2 = time.perf_counter()
        point, raw = policy(mask_failed(img, failed) if verify else img, hud.target)
        rec["model_s"] = time.perf_counter() - t2
        rec["pred"], rec["raw"] = point, raw
        if point is None:
            rec["action"] = "none"
            steps.append(rec)
            if not verify:
                continue
            break
        cx, cy = min(WIDTH - 1, max(0, round(point[0] * WIDTH))), min(HEIGHT - 1, max(0, round(point[1] * HEIGHT)))
        sx, sy = region.left + cx, region.top + cy
        rec["client_xy"], rec["screen_xy"] = [cx, cy], [sx, sy]
        t3 = time.perf_counter()
        ctl.click(sx, sy)  # raises SafetyError (nothing clicked) if any check fails
        rec["click_s"] = time.perf_counter() - t3
        rec["decision_to_click_s"] = time.perf_counter() - t0
        if not live:
            steps.append(rec)
            break  # dry run: the screen never changes, one prediction per game
        if verify:
            t4 = time.perf_counter()
            verdict, prev = "no_effect", img
            while time.perf_counter() - t4 < SETTLE_TIMEOUT:
                time.sleep(0.05)
                now = cap.grab(client_region(hwnd))
                if same(now, prev):
                    h2 = read_hud(now)
                    if (h2.found, h2.lives, h2.state, h2.target) != (hud.found, hud.lives, hud.state, hud.target):
                        verdict = "hit" if h2.found > hud.found else "miss" if h2.lives < hud.lives else "changed"
                        break
                prev = now
            rec["verify"], rec["verify_s"] = verdict, time.perf_counter() - t4
            if verdict == "miss":
                failed.append((cx, cy))
        else:
            time.sleep(0.1)
        steps.append(rec)
    return steps


def score(events, gid):
    clicks = [e for e in events if e["event"] == "click" and e["game"] == gid]
    last = clicks[-1] if clicks else {"found": 0, "lives": 3}
    res = [c["result"] for c in clicks]
    return {"found": last["found"], "lives": last["lives"], "won": "win" in res,
            "clicks": len(clicks), "hits": res.count("hit") + res.count("win"),
            "misses": res.count("miss") + res.count("lose"), "ignored": res.count("ignored"),
            "after_over": res.count("over"), "click_log": clicks}


# ---- modes --------------------------------------------------------------------------------------
def run_play(a, policy):
    win = GameWindow(a.out.with_suffix(".window.jsonl"))
    rows = []
    try:
        if not ensure_foreground(win.hwnd):  # the dry run checks the same safety rules
            raise SystemExit("game window is not in the foreground; not clicking anything")
        safety = SafetyGuard(TITLE, win.hwnd, max_clicks=a.max_clicks)
        ctl = InputController(safety, enable_live=a.live)
        cap = ScreenCapture()
        conds = [c.split(":") for c in a.conditions.split(",")]
        for p in a.presets.split(","):
            for g in range(a.games):
                seed = SEED0 + g
                for vmode, trans in conds:
                    lo, hi = (int(x) for x in trans.split("-"))
                    gid = f"{p}-{seed}-{vmode}-{trans}"
                    win.new_game(gid, p, seed, a.style, (lo, hi))
                    err = None
                    try:
                        if a.live:
                            safety.verify()
                        steps = play_game(policy, cap, ctl, safety, win.hwnd, vmode == "on", a.live)
                    except SafetyError as e:
                        err, steps = f"{e.kind}: {e}", []
                    time.sleep(1.0 if a.live else 0.0)  # let the last transition finish before scoring
                    row = {"game": gid, "preset": p, "seed": seed, "verify": vmode, "transition_ms": [lo, hi],
                           "safety_abort": err, "steps": steps}
                    if a.live:
                        row.update(score(win.events(), gid))
                    else:  # dry run: would the predicted click have hit? (harness-side check)
                        gm = Game.new(p, seed, a.style)
                        xy = steps[0].get("client_xy") if steps else None
                        row["dry_hit"] = bool(xy and gm.target.contains(*xy))
                    rows.append(row)
                    print(json.dumps({k: row.get(k) for k in ("game", "won", "found", "clicks", "misses",
                                                             "ignored", "dry_hit", "safety_abort")}), flush=True)
                    if err:
                        raise SystemExit(f"safety abort: {err}")
    finally:
        win.close()
        with open(a.out.with_suffix(".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summ = summarize(rows, a.live)
        a.out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ, indent=1))


def summarize(rows, live):
    out = {}
    keys = sorted({(r["verify"], tuple(r["transition_ms"])) for r in rows})
    for v, tr in keys:
        for p in [None, *PRESETS]:
            sub = [r for r in rows if r["verify"] == v and tuple(r["transition_ms"]) == tr and (p is None or r["preset"] == p)]
            if not sub:
                continue
            k = f"verify={v} transition={tr[0]}-{tr[1]}" + (f" {p}" if p else "")
            st = [s for r in sub for s in r["steps"] if "decision_to_click_s" in s]
            d = {"games": len(sub), "safety_aborts": sum(bool(r["safety_abort"]) for r in sub)}
            if live:
                clicks = sum(r["clicks"] for r in sub)
                d.update(win_rate=mean(r["won"] for r in sub), mean_found=mean(r["found"] for r in sub),
                         clicks=clicks, misses=sum(r["misses"] for r in sub), ignored=sum(r["ignored"] for r in sub),
                         after_over=sum(r["after_over"] for r in sub),
                         click_accuracy=sum(r["hits"] for r in sub) / clicks if clicks else 0.0,
                         verify_s_median=median([s["verify_s"] for s in st if "verify_s" in s]) if v == "on" and st else None)
            else:
                d["dry_hit_rate"] = mean(r["dry_hit"] for r in sub)
            if st:
                d["decision_to_click_s_median"] = median(s["decision_to_click_s"] for s in st)
                d["model_s_median"] = median(s["model_s"] for s in st)
                d["capture_s_median"] = median(s["capture_s"] for s in st)
            out[k] = d
    return out


def run_calibrate(a):
    """Click the true centres of objects (computed by the harness) through the full capture/safety/
    input path and compare with where the window says it was clicked."""
    win = GameWindow(a.out.with_suffix(".window.jsonl"))
    try:
        if not ensure_foreground(win.hwnd):
            raise SystemExit("game window is not in the foreground")
        safety = SafetyGuard(TITLE, win.hwnd)
        ctl = InputController(safety, enable_live=True)
        cap = ScreenCapture()
        errs, hits, n, identical = [], 0, 0, 0
        for p in PRESETS:
            for g in range(a.games):
                seed = SEED0 + 900_000 + g
                gid = f"cal-{p}-{seed}"
                win.new_game(gid, p, seed, "default", (0, 0))
                gm = Game.new(p, seed)
                from showui_game.findit import render

                identical += same(cap.grab(client_region(win.hwnd)), render(gm))
                region = client_region(win.hwnd)
                expected = []
                while not gm.over:
                    t = gm.target
                    cx, cy = t.x + t.w // 2, t.y + t.h // 2
                    expected.append((cx, cy))
                    gm.click(cx, cy)
                    ctl.click(region.left + cx, region.top + cy)
                    time.sleep(0.15)
                time.sleep(0.3)
                clicks = [e for e in win.events() if e["event"] == "click" and e["game"] == gid]
                for (ex, ey), c in zip(expected, clicks):
                    errs.append(max(abs(c["px"] - ex), abs(c["py"] - ey)))
                    hits += c["result"] in ("hit", "win")
                    n += 1
        summ = {"clicks": n, "hits": hits, "max_px_error": max(errs), "mean_px_error": mean(errs),
                "screens_pixel_identical_to_render": f"{identical}/{len(PRESETS) * a.games}"}
        a.out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ, indent=1))
    finally:
        win.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("play", "dryrun", "calibrate"), required=True)
    ap.add_argument("--live", action="store_true", help="really move and click the mouse (default: dry run)")
    ap.add_argument("--agent", choices=("showui", "rule"), default="showui")
    ap.add_argument("--model-dir", default=str(ROOT / "checkpoints" / "rq3f_n5000"))
    ap.add_argument("--conditions", default="off:0-0", help="verify:transition list, e.g. off:0-0,on:300-900")
    ap.add_argument("--presets", default="easy,medium,hard")
    ap.add_argument("--style", default="default")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--max-clicks", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.mode == "calibrate":
        return run_calibrate(a)
    if a.mode == "dryrun":
        a.live = False
    policy = ShowUIPolicy(a.model_dir) if a.agent == "showui" else RulePolicy()
    run_play(a, policy)


if __name__ == "__main__":
    main()
