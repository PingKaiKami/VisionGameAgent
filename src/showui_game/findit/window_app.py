"""Find-It as a real desktop window (RQ4). The agent never talks to this process: it only sees the
screen and moves the mouse. The experiment harness starts games over stdin and reads this
window's event log afterwards to score them.

    python -m showui_game.findit.window_app --log results/rq4_window.jsonl [--x 120 --y 120]

stdin, one JSON object per line:
    {"cmd": "new", "id": "...", "preset": "easy", "seed": 3000000, "style": "default",
     "transition_ms": [300, 900]}
    {"cmd": "quit"}

transition_ms: after a hit, the found object is ringed and the bar keeps the old target for a random
time in this range before the screen moves on; clicks during that time are ignored (like UI
animations in real games). [0, 0] = instant.

Every received click is logged with the game's verdict (hit/miss/win/lose/over/ignored).
"""
from __future__ import annotations

import argparse
import json
import queue
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from PIL import ImageDraw, ImageTk  # noqa: E402

from showui_game.deploy.win import enable_dpi_awareness  # noqa: E402
from showui_game.findit.game import HEIGHT, WIDTH, Game, render  # noqa: E402

TITLE = "ShowUI Find-It"


class App:
    def __init__(self, root, log_path: Path):
        import tkinter as tk

        self.root = root
        self.log = open(log_path, "a", encoding="utf-8")
        self.label = tk.Label(root, borderwidth=0, highlightthickness=0, cursor="crosshair")
        self.label.pack()
        self.label.bind("<Button-1>", self.on_click)
        self.cmds: queue.Queue = queue.Queue()
        self.game = None
        self.gid = None
        self.busy_until = 0.0
        self.rng = random.Random(0)
        self.trans = (0, 0)
        self.photo = None
        threading.Thread(target=self.read_stdin, daemon=True).start()
        root.after(30, self.poll)

    def emit(self, **ev):
        ev["t"] = time.time()
        self.log.write(json.dumps(ev) + "\n")
        self.log.flush()

    def show(self, img):
        self.photo = ImageTk.PhotoImage(img)
        self.label.configure(image=self.photo)

    def read_stdin(self):
        for line in sys.stdin:
            line = line.strip()
            if line:
                self.cmds.put(json.loads(line))
        self.cmds.put({"cmd": "quit"})

    def poll(self):
        while not self.cmds.empty():
            c = self.cmds.get()
            if c["cmd"] == "quit":
                self.log.close()
                self.root.destroy()
                return
            if c["cmd"] == "new":
                self.game = Game.new(c["preset"], c["seed"], c.get("style", "default"))
                self.gid = c["id"]
                self.trans = tuple(c.get("transition_ms", (0, 0)))
                self.rng = random.Random(f"{c['seed']}-trans")
                self.busy_until = 0.0
                self.show(render(self.game))
                self.root.update_idletasks()
                self.emit(event="new", game=self.gid, preset=c["preset"], seed=c["seed"],
                          style=self.game.style, transition_ms=list(self.trans))
        self.root.after(30, self.poll)

    def on_click(self, ev):
        g = self.game
        if g is None:
            return
        now = time.time()
        if now < self.busy_until:
            self.emit(event="click", game=self.gid, px=ev.x, py=ev.y, result="ignored",
                      found=len(g.found), lives=g.lives)
            return
        target = g.target
        result = g.click(ev.x, ev.y)
        obj = g.object_at(ev.x, ev.y) if result in ("miss", "lose") else None
        self.emit(event="click", game=self.gid, px=ev.x, py=ev.y, result=result,
                  target=target.name if target else None, clicked=obj.name if obj else None,
                  found=len(g.found), lives=g.lives)
        if result in ("hit", "win") and self.trans[1] > 0:
            delay = self.rng.uniform(*self.trans) / 1000
            self.busy_until = now + delay
            # ring the found object but keep it (and the old bar) on screen until the delay ends
            found, g.found = g.found, g.found[:-1]
            img = render(g)
            g.found = found
            d = ImageDraw.Draw(img)
            d.ellipse([target.x - 6, target.y - 6, target.x + target.w + 6, target.y + target.h + 6],
                      outline=(40, 200, 60), width=4)
            self.show(img)
            self.root.after(int(delay * 1000), lambda gid=self.gid: self.finish(gid))
        else:
            self.show(render(g))

    def finish(self, gid):
        if gid == self.gid and self.game is not None:
            self.show(render(self.game))


def main():
    import tkinter as tk

    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--x", type=int, default=120)
    ap.add_argument("--y", type=int, default=120)
    a = ap.parse_args()
    enable_dpi_awareness()  # 1 screen pixel = 1 image pixel
    root = tk.Tk()
    root.title(TITLE)
    root.geometry(f"{WIDTH}x{HEIGHT}+{a.x}+{a.y}")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    app = App(root, a.log)
    app.show(render(Game.new("easy", 0)))
    root.update()
    root.lift()
    root.focus_force()
    app.emit(event="ready", hwnd=int(root.wm_frame(), 16))
    root.mainloop()


if __name__ == "__main__":
    main()
