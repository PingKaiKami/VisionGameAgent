"""Mouse controller (adapted from VisionChessAgent input_controller.py). Dry-run by default: actions
are only recorded. With enable_live=True it uses pyautogui (FAILSAFE on) and checks the safety
guard before moving and again before pressing the button."""
from __future__ import annotations

import atexit
from typing import Any

from .safety import SafetyGuard, UserInterference


class InputController:
    def __init__(self, safety: SafetyGuard, *, enable_live: bool = False, move_duration: float = 0.1,
                 backend: Any | None = None):
        self.safety = safety
        self.enable_live = enable_live
        self.move_duration = move_duration
        if backend is None and enable_live:
            import pyautogui

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.02
            backend = pyautogui
        self.backend = backend
        self.actions: list[tuple] = []
        self._button_down = False
        atexit.register(self.release_all)

    @property
    def dry_run(self) -> bool:
        return not self.enable_live

    def click(self, x: int, y: int) -> None:
        self.safety.verify((x, y))
        self.actions.append(("click", x, y))
        if not self.enable_live:
            return
        try:
            self._move(x, y)
            self.safety.note_cursor()  # the agent's own move
            self.safety.verify((x, y))  # again, right before pressing
            self._button_down = True
            self.backend.click()
            self._button_down = False
            self.safety.clicks += 1
            self.safety.note_cursor()
        except BaseException:
            self.release_all()
            raise

    def _move(self, x: int, y: int, steps: int = 10, tol: int = 3) -> None:
        """Move in small steps; before each step the pointer must still be where we put it, so a
        user moving the mouse during the agent's own movement is caught (a single tweened move
        would carry the pointer on to the target and hide it)."""
        sx, sy = self.backend.position()
        last = (sx, sy)
        if self.safety.last_cursor is not None and max(abs(sx - self.safety.last_cursor[0]),
                                                       abs(sy - self.safety.last_cursor[1])) > self.safety.move_tolerance:
            raise UserInterference(f"pointer at {(sx, sy)}, left at {self.safety.last_cursor}")
        for i in range(1, steps + 1):
            px, py = self.backend.position()
            if abs(px - last[0]) > tol or abs(py - last[1]) > tol:
                raise UserInterference(f"pointer moved to {(px, py)} during the agent's move (expected {last})")
            last = (round(sx + (x - sx) * i / steps), round(sy + (y - sy) * i / steps))
            self.backend.moveTo(*last, duration=0)
            self._sleep(self.move_duration / steps)
        px, py = self.backend.position()
        if abs(px - x) > tol or abs(py - y) > tol:
            raise UserInterference(f"pointer at {(px, py)}, expected {(x, y)}")

    @staticmethod
    def _sleep(s):
        import time

        time.sleep(s)

    def release_all(self) -> None:
        if self._button_down and self.backend is not None:
            try:
                self.backend.mouseUp()
            except Exception:
                pass
            self._button_down = False
