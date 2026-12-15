"""Safety guard checked before every mouse action (adapted from VisionChessAgent safety.py).

A click is allowed only if all of these hold, otherwise SafetyError is raised and nothing is clicked:
  * the foreground window is the game window (same handle and title as when the run started);
  * the point is inside the safety box: the game's client area shrunk by `margin` pixels;
  * the mouse is not in a screen corner (moving it to a corner is the user's abort gesture);
  * the mouse is where the agent left it (if the user moved it, the agent stops);
  * the run has not used up its click budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .geometry import Region
from .win import WindowInfo, client_region, cursor_pos, get_foreground_window, screen_size


class SafetyError(RuntimeError):
    kind = "safety"


class ForegroundError(SafetyError):
    kind = "foreground"


class OutOfBoxError(SafetyError):
    kind = "out_of_box"


class CornerAbort(SafetyError):
    kind = "corner"


class UserInterference(SafetyError):
    kind = "user_moved_mouse"


class BudgetExceeded(SafetyError):
    kind = "click_budget"


@dataclass
class SafetyGuard:
    expected_title: str
    expected_handle: int
    margin: int = 2
    corner_px: int = 8
    move_tolerance: int = 6
    max_clicks: int = 10_000
    window_provider: Callable[[], WindowInfo] = get_foreground_window
    client_provider: Callable[[int], Region] = client_region
    cursor_provider: Callable[[], tuple[int, int]] = cursor_pos
    screen_provider: Callable[[], tuple[int, int]] = screen_size
    last_cursor: tuple[int, int] | None = None
    clicks: int = 0
    events: list = field(default_factory=list)

    def box(self) -> Region:
        c = self.client_provider(self.expected_handle)
        m = self.margin
        return Region(c.left + m, c.top + m, c.width - 2 * m, c.height - 2 * m)

    def _fail(self, err: SafetyError):
        self.events.append(err.kind)
        raise err

    def check_user(self) -> None:
        """Corner abort and user-interference checks (no point needed)."""
        x, y = self.cursor_provider()
        w, h = self.screen_provider()
        c = self.corner_px
        if (x < c or x >= w - c) and (y < c or y >= h - c):
            self._fail(CornerAbort(f"mouse in screen corner at {(x, y)}: aborting"))
        if self.last_cursor is not None:
            lx, ly = self.last_cursor
            if abs(x - lx) > self.move_tolerance or abs(y - ly) > self.move_tolerance:
                self._fail(UserInterference(f"mouse moved from {self.last_cursor} to {(x, y)} by someone else"))

    def verify(self, point: tuple[int, int] | None = None) -> Region:
        self.check_user()
        win = self.window_provider()
        if win.handle != self.expected_handle or self.expected_title.casefold() not in win.title.casefold():
            self._fail(ForegroundError(f"foreground window is {win.title!r}, not the game"))
        box = self.box()
        if point is not None:
            if not box.contains_point(*point):
                self._fail(OutOfBoxError(f"point {point} outside safety box {box}"))
            if self.clicks >= self.max_clicks:
                self._fail(BudgetExceeded(f"click budget {self.max_clicks} used up"))
        return box

    def note_cursor(self) -> None:
        """Remember where the agent left the mouse."""
        self.last_cursor = self.cursor_provider()
