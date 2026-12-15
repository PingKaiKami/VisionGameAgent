"""Minesweeper rules (RQ3 test game).

Classic rules: the first click is never a mine and opens its 3x3 neighbourhood when possible;
revealing a 0 flood-fills; the game is won when every non-mine cell is revealed.
No flags: an agent only ever reveals cells, so one action = one click on a cell.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

HIDDEN = -1   # value of an unrevealed cell in Board.view()
MINE = 9      # value of a revealed mine (only after a loss)

PRESETS = {
    "beginner": (9, 9, 10),
    "intermediate": (16, 16, 40),
}


def neighbours(r: int, c: int, rows: int, cols: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    yield rr, cc


@dataclass
class Board:
    rows: int
    cols: int
    n_mines: int
    seed: int = 0
    mines: set = field(default_factory=set)
    revealed: set = field(default_factory=set)
    lost: bool = False
    exploded: tuple | None = None

    @classmethod
    def preset(cls, name: str, seed: int = 0) -> "Board":
        rows, cols, mines = PRESETS[name]
        return cls(rows, cols, mines, seed)

    # ---- state -------------------------------------------------------------------------------
    @property
    def started(self) -> bool:
        return bool(self.mines)

    @property
    def won(self) -> bool:
        return self.started and not self.lost and len(self.revealed) == self.rows * self.cols - self.n_mines

    @property
    def over(self) -> bool:
        return self.lost or self.won

    def count(self, r: int, c: int) -> int:
        return sum((n in self.mines) for n in neighbours(r, c, self.rows, self.cols))

    def view(self) -> list[list[int]]:
        """What a player sees: HIDDEN, 0-8, or MINE (mines are shown only once the game is lost)."""
        out = [[HIDDEN] * self.cols for _ in range(self.rows)]
        for r, c in self.revealed:
            out[r][c] = self.count(r, c)
        if self.lost:
            for r, c in self.mines:
                out[r][c] = MINE
        return out

    def hidden_cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.rows) for c in range(self.cols) if (r, c) not in self.revealed]

    # ---- actions -----------------------------------------------------------------------------
    def _place_mines(self, safe_r: int, safe_c: int) -> None:
        rng = random.Random(self.seed)
        cells = [(r, c) for r in range(self.rows) for c in range(self.cols)]
        keep_out = {(safe_r, safe_c), *neighbours(safe_r, safe_c, self.rows, self.cols)}
        if self.rows * self.cols - len(keep_out) < self.n_mines:  # tiny boards: only the clicked cell is safe
            keep_out = {(safe_r, safe_c)}
        self.mines = set(rng.sample([p for p in cells if p not in keep_out], self.n_mines))

    def reveal(self, r: int, c: int) -> str:
        """Reveal one cell. Returns 'invalid' (outside / already open / game over), 'mine', 'win' or 'ok'."""
        if self.over or not (0 <= r < self.rows and 0 <= c < self.cols) or (r, c) in self.revealed:
            return "invalid"
        if not self.started:
            self._place_mines(r, c)
        if (r, c) in self.mines:
            self.lost, self.exploded = True, (r, c)
            return "mine"
        stack = [(r, c)]
        while stack:
            cell = stack.pop()
            if cell in self.revealed:
                continue
            self.revealed.add(cell)
            if self.count(*cell) == 0:
                stack.extend(n for n in neighbours(*cell, self.rows, self.cols) if n not in self.revealed)
        return "win" if self.won else "ok"
