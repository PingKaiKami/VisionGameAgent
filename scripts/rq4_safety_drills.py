"""RQ4 safety drills: disturb a live run from outside and check what the safety layer does.

Each drill starts a live run (rule agent, hard games, verification on; the safety layer does not
depend on the agent), waits until it has clicked a few times, then applies one disturbance:
  focus    another window (a small test window of ours) takes the foreground
  mouse    "the user" moves the mouse elsewhere
  corner   "the user" moves the mouse into a screen corner (the abort gesture)
  move     the game window is moved 200 px while the agent is playing (should NOT abort)
Expected: the first three stop the agent with the matching reason and no click lands after the
disturbance; "move" keeps playing and keeps hitting.

    python scripts/rq4_safety_drills.py --out results/rq4/drills.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from showui_game.deploy.win import enable_dpi_awareness, find_window, screen_size  # noqa: E402
from showui_game.findit.window_app import TITLE  # noqa: E402

INTRUDER = """
import tkinter as tk, ctypes
try: ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception: pass
r = tk.Tk(); r.title('RQ4 drill intruder'); r.geometry('300x120+1500+300')
tk.Label(r, text='drill: focus stolen', font=('Segoe UI', 14)).pack(expand=True)
r.attributes('-topmost', True); r.after(6000, r.destroy); r.mainloop()
"""


def window_clicks(log: Path):
    out = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("event") == "click":
                out.append(e)
    return out


def drill(kind: str, out_dir: Path):
    import pyautogui

    pyautogui.FAILSAFE = False  # this process plays "the user"; the agent keeps its own fail-safe
    enable_dpi_awareness()
    tag = out_dir / f"drill_{kind}"
    log = tag.with_suffix(".window.jsonl")
    if log.exists():
        log.unlink()
    agent = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "rq4_findit_live.py"), "--mode", "play", "--live",
                              "--agent", "rule", "--conditions", "on:0-0", "--presets", "hard", "--games", "6",
                              "--out", str(tag)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pyautogui.moveTo(1300, 900)  # start from a neutral spot (a previous drill may have left it in a corner)
    t0 = time.time()
    while len(window_clicks(log)) < 4 and time.time() - t0 < 60:
        time.sleep(0.05)
    n_before = len(window_clicks(log))
    t_dist = time.time()
    intr = None
    if kind == "focus":
        intr = subprocess.Popen([sys.executable, "-c", INTRUDER])
        time.sleep(1.0)
        back = pyautogui.position()
        pyautogui.click(1650, 360)  # the user clicks the other window ...
        pyautogui.moveTo(*back)     # ... and puts the mouse back, so only the focus changed
        t_dist = time.time()        # the disturbance starts when the other window has the focus
    elif kind == "mouse":
        pyautogui.moveTo(1800, 1000, duration=0.1)
    elif kind == "corner":
        w, h = screen_size()
        pyautogui.moveTo(w - 1, h - 1, duration=0.1)
    elif kind == "move":
        hwnd = find_window(TITLE)
        SWP_NOSIZE, SWP_NOZORDER = 0x1, 0x4
        import ctypes.wintypes as wt

        rect = wt.RECT()
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
        ctypes.windll.user32.SetWindowPos(hwnd, 0, rect.left + 200, rect.top + 100, 0, 0, SWP_NOSIZE | SWP_NOZORDER)
    try:
        output, _ = agent.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        agent.kill()
        output = "timeout"
    if intr:
        intr.wait()
    clicks = window_clicks(log)
    after = [c for c in clicks if c["t"] > t_dist + 0.05]
    rows = [json.loads(l) for l in tag.with_suffix(".jsonl").read_text().splitlines()] if tag.with_suffix(".jsonl").exists() else []
    aborts = [r["safety_abort"] for r in rows if r.get("safety_abort")]
    res = {"drill": kind, "clicks_before": n_before, "clicks_after_disturbance": len(after),
           "hits_after_disturbance": sum(c["result"] in ("hit", "win") for c in after),
           "abort": aborts[0] if aborts else None, "agent_exit": agent.returncode,
           "games_finished": len(rows)}
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "rq4" / "drills.json")
    ap.add_argument("--drills", default="focus,mouse,corner,move")
    a = ap.parse_args()
    res = [drill(k, a.out.parent) for k in a.drills.split(",")]
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
