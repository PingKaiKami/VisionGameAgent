"""Rule-based Minesweeper solver: works only from what a player sees (Board.view()).

deduce(view) -> (safe, mines): cells that are certainly safe / certainly mines given the visible
numbers. Two stages:
  1. local rules (a number's remaining mines = 0 or = its hidden neighbours; subset rule for
     pairs of constraints), iterated to a fixpoint;
  2. exact enumeration of every consistent mine layout on each frontier component (components
     larger than MAX_ENUM cells are left to stage 1).
A cell is "safe" in the RQ3 labels exactly when deduce() says so.

choose(view, n_mines) -> (r, c): the move the rule baseline plays: a certain-safe cell if there is
one, otherwise the hidden cell with the lowest estimated mine probability.
"""
from __future__ import annotations

from itertools import combinations

from .game import HIDDEN, neighbours

MAX_ENUM = 22


def _constraints(view, known_mines):
    rows, cols = len(view), len(view[0])
    out = []
    for r in range(rows):
        for c in range(cols):
            v = view[r][c]
            if 0 <= v <= 8:
                hidden = {n for n in neighbours(r, c, rows, cols) if view[n[0]][n[1]] == HIDDEN}
                flagged = hidden & known_mines
                unknown = frozenset(hidden - flagged)
                if unknown:
                    out.append((unknown, v - len(flagged)))
    return out


def _rules(view):
    safe, mines = set(), set()
    while True:
        cons = [(cells - safe, k) for cells, k in _constraints(view, mines)]
        cons = list({(cells, k) for cells, k in cons if cells})
        new_safe, new_mines = set(), set()
        for cells, k in cons:
            if k == 0:
                new_safe |= cells
            elif k == len(cells):
                new_mines |= cells
        for (a, ka), (b, kb) in combinations(cons, 2):
            for (small, ks), (big, kbig) in (((a, ka), (b, kb)), ((b, kb), (a, ka))):
                if small < big:
                    rest, kr = big - small, kbig - ks
                    if kr == 0:
                        new_safe |= rest
                    elif kr == len(rest):
                        new_mines |= rest
        new_safe -= safe
        new_mines -= mines
        if not new_safe and not new_mines:
            return safe, mines
        safe |= new_safe
        mines |= new_mines


def _components(cons):
    """Group constraints that share cells."""
    groups: list[tuple[set, list]] = []
    for cells, k in cons:
        merged_cells, merged_cons = set(cells), [(cells, k)]
        rest = []
        for g_cells, g_cons in groups:
            if g_cells & merged_cells:
                merged_cells |= g_cells
                merged_cons += g_cons
            else:
                rest.append((g_cells, g_cons))
        groups = rest + [(merged_cells, merged_cons)]
    return groups


def _enumerate(cells, cons):
    """Count, for each cell, in how many consistent layouts it holds a mine. Returns (counts, n_layouts)."""
    order = sorted(cells)
    index = {cell: i for i, cell in enumerate(order)}
    cons_idx = [([index[c] for c in cs], k) for cs, k in cons]
    by_var = [[] for _ in order]
    for j, (vs, _) in enumerate(cons_idx):
        for v in vs:
            by_var[v].append(j)
    assign = [0] * len(order)
    counts = [0] * len(order)
    total = 0

    def ok(var):
        for j in by_var[var]:
            vs, k = cons_idx[j]
            placed = sum(assign[v] for v in vs if v <= var)
            left = sum(1 for v in vs if v > var)
            if placed > k or placed + left < k:
                return False
        return True

    def rec(var):
        nonlocal total
        if var == len(order):
            total += 1
            for i, a in enumerate(assign):
                counts[i] += a
            return
        for val in (0, 1):
            assign[var] = val
            if ok(var):
                rec(var + 1)
        assign[var] = 0

    rec(0)
    return {cell: counts[i] for cell, i in index.items()}, total


def analyse(view):
    """Return (safe, mines, prob) where prob maps frontier cells to estimated mine probability."""
    safe, mines = _rules(view)
    prob = {}
    cons = [(cells - safe, k) for cells, k in _constraints(view, mines)]
    cons = [(frozenset(c), k) for c, k in cons if c]
    for cells, group in _components(cons):
        if len(cells) > MAX_ENUM:
            continue
        counts, total = _enumerate(cells, group)
        if total == 0:
            continue
        for cell, n in counts.items():
            prob[cell] = n / total
            if n == 0:
                safe.add(cell)
            elif n == total:
                mines.add(cell)
    for cell in safe:
        prob[cell] = 0.0
    for cell in mines:
        prob[cell] = 1.0
    return safe, mines, prob


def deduce(view):
    safe, mines, _ = analyse(view)
    return safe, mines


def choose(view, n_mines: int):
    rows, cols = len(view), len(view[0])
    hidden = [(r, c) for r in range(rows) for c in range(cols) if view[r][c] == HIDDEN]
    if len(hidden) == rows * cols:
        return rows // 2, cols // 2
    safe, mines, prob = analyse(view)
    if safe:
        return min(safe)
    frontier_mass = sum(p for cell, p in prob.items() if cell not in mines)
    others = [h for h in hidden if h not in prob]
    left = max(0.0, n_mines - len(mines) - frontier_mass)
    p_other = left / len(others) if others else 1.0
    candidates = [(prob.get(h, p_other), h) for h in hidden if h not in mines]
    return min(candidates)[1]
