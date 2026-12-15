"""RQ4 safety guard, dry-run controller and HUD reader (no real mouse or window needed)."""
import pytest

from showui_game.deploy.geometry import Region
from showui_game.deploy.input_controller import InputController
from showui_game.deploy.safety import (BudgetExceeded, CornerAbort, ForegroundError, OutOfBoxError, SafetyGuard,
                                       UserInterference)
from showui_game.deploy.win import WindowInfo
from showui_game.findit import Game, render
from showui_game.findit.hud import read_hud


def make_guard(fg_handle=7, title="ShowUI Find-It", cursor=(500, 500), **kw):
    state = {"fg": fg_handle, "title": title, "cursor": cursor}
    g = SafetyGuard(
        "ShowUI Find-It", 7,
        window_provider=lambda: WindowInfo(state["fg"], state["title"], Region(0, 0, 2560, 1440)),
        client_provider=lambda h: Region(100, 100, 800, 600),
        cursor_provider=lambda: state["cursor"],
        screen_provider=lambda: (2560, 1440), **kw)
    return g, state


def test_point_must_be_in_safety_box():
    g, _ = make_guard()
    g.verify((101 + 2, 150))
    for p in [(99, 150), (100, 150), (899, 300), (500, 99), (500, 699), (2000, 300)]:
        with pytest.raises(OutOfBoxError):
            g.verify(p)


def test_foreground_must_be_the_game():
    g, s = make_guard()
    s["fg"] = 8
    with pytest.raises(ForegroundError):
        g.verify((500, 300))
    s["fg"], s["title"] = 7, "Notepad"
    with pytest.raises(ForegroundError):
        g.verify((500, 300))


@pytest.mark.parametrize("corner", [(0, 0), (2559, 0), (0, 1439), (2555, 1435)])
def test_corner_aborts(corner):
    g, _ = make_guard(cursor=corner)
    with pytest.raises(CornerAbort):
        g.verify((500, 300))


def test_user_moving_mouse_stops_agent():
    g, s = make_guard()
    g.note_cursor()
    s["cursor"] = (503, 497)  # within tolerance
    g.verify((500, 300))
    s["cursor"] = (560, 500)
    with pytest.raises(UserInterference):
        g.verify((500, 300))
    assert g.events == ["user_moved_mouse"]


def test_click_budget():
    g, _ = make_guard(max_clicks=1)
    g.clicks = 1
    with pytest.raises(BudgetExceeded):
        g.verify((500, 300))


def test_dry_run_records_but_still_checks():
    g, _ = make_guard()
    ctl = InputController(g)  # dry run by default, no backend
    ctl.click(500, 300)
    assert ctl.dry_run and ctl.actions == [("click", 500, 300)]
    with pytest.raises(OutOfBoxError):
        ctl.click(50, 50)
    assert len(ctl.actions) == 1


def test_hud_reads_both_styles():
    for style in ("default", "alt"):
        g = Game.new("hard", 5, style)
        h = read_hud(render(g))
        assert (h.state, h.target, h.found, h.lives) == ("play", g.target.name, 0, 3)
        t = g.target
        g.click(t.x + t.w / 2, t.y + t.h / 2)
        g.click(1, 599)
        h = read_hud(render(g))
        assert (h.target, h.found, h.lives) == (g.target.name, 1, 2)


class FakeMouse:
    """pyautogui stand-in; `hijack_at` = after that many moves the 'user' drags the pointer away."""

    def __init__(self, start=(500, 300), hijack_at=None):
        self.pos, self.moves, self.hijack_at, self.clicked = start, 0, hijack_at, 0

    def position(self):
        return self.pos

    def moveTo(self, x, y, duration=0):
        self.pos = (x, y)
        self.moves += 1
        if self.moves == self.hijack_at:
            self.pos = (1800, 1000)

    def click(self):
        self.clicked += 1

    def mouseUp(self):
        pass


def live_guard_and_mouse(hijack_at=None):
    m = FakeMouse(hijack_at=hijack_at)
    g, s = make_guard()
    g.cursor_provider = m.position
    return InputController(g, enable_live=True, backend=m, move_duration=0), m


def test_live_click_moves_in_steps_and_clicks():
    ctl, m = live_guard_and_mouse()
    ctl.click(700, 400)
    assert m.pos == (700, 400) and m.clicked == 1 and m.moves == 10


def test_user_moving_mouse_during_agent_move_is_caught():
    ctl, m = live_guard_and_mouse(hijack_at=4)
    with pytest.raises(UserInterference):
        ctl.click(700, 400)
    assert m.clicked == 0
