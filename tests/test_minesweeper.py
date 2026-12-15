import itertools
import random

from showui_game.minesweeper import HIDDEN, Board, Layout, render
from showui_game.minesweeper.game import neighbours
from showui_game.minesweeper.perception import read_board
from showui_game.minesweeper.solver import choose, deduce


def test_first_click_is_safe_and_opens_area():
    for seed in range(50):
        b = Board.preset("beginner", seed)
        assert b.reveal(4, 4) in ("ok", "win")
        assert (4, 4) not in b.mines and len(b.mines) == 10
        assert all(n not in b.mines for n in neighbours(4, 4, 9, 9))
        assert b.reveal(4, 4) == "invalid"


def test_win_when_all_safe_cells_revealed():
    b = Board(4, 4, 2, seed=1)
    b.reveal(0, 0)
    for r, c in b.hidden_cells():
        if (r, c) not in b.mines:
            b.reveal(r, c)
    assert b.won and b.over and not b.lost


def _brute_force(view):
    """Certain safe/mine cells by enumerating every layout of the frontier (tiny boards only)."""
    rows, cols = len(view), len(view[0])
    hidden = [(r, c) for r in range(rows) for c in range(cols) if view[r][c] == HIDDEN]
    frontier = [h for h in hidden if any(view[n[0]][n[1]] >= 0 for n in neighbours(*h, rows, cols))]
    layouts = []
    for bits in itertools.product((0, 1), repeat=len(frontier)):
        mines = {f for f, b in zip(frontier, bits) if b}
        if all(view[r][c] == sum(n in mines for n in neighbours(r, c, rows, cols))
               for r in range(rows) for c in range(cols) if 0 <= view[r][c] <= 8):
            layouts.append(mines)
    safe = {f for f in frontier if all(f not in m for m in layouts)}
    mines = {f for f in frontier if all(f in m for m in layouts)}
    return safe, mines


def test_deduce_matches_brute_force_and_is_sound():
    rng = random.Random(0)
    checked = 0
    for seed in range(300):
        b = Board(6, 6, 7, seed=seed)
        b.reveal(rng.randrange(6), rng.randrange(6))
        if b.over:
            continue
        view = b.view()
        safe, mines = deduce(view)
        assert not (safe & b.mines) and mines <= b.mines
        frontier_n = sum(1 for h in b.hidden_cells()
                         if any(view[n[0]][n[1]] >= 0 for n in neighbours(*h, 6, 6)))
        if frontier_n <= 16:
            assert (safe, mines) == _brute_force(view)
            checked += 1
    assert checked > 50


def test_rule_agent_wins_most_beginner_games():
    wins = 0
    for seed in range(60):
        b = Board.preset("beginner", 10_000 + seed)
        while not b.over:
            b.reveal(*choose(b.view(), b.n_mines))
        wins += b.won
    assert wins >= 45  # a good solver wins ~90% of beginner games


def test_layout_point_to_cell_round_trip():
    lay = Layout(16, 16)
    for r, c in [(0, 0), (15, 15), (3, 11)]:
        assert lay.cell_at(*lay.cell_center_norm(r, c)) == (r, c)
    assert lay.cell_at(0.001, 0.001) is None


def test_perception_reads_rendered_boards():
    for seed in range(5):
        b = Board.preset("intermediate", seed)
        b.reveal(8, 8)
        img, lay = render(b.view(), b.n_mines)
        assert read_board(img, lay) == b.view()
        big = img.resize((img.width * 2, img.height * 2))
        assert read_board(big, lay) == b.view()
