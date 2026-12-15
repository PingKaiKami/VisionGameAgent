"""RQ3 test game: Minesweeper (rules, renderer, rule-based solver and template perception)."""
from .game import HIDDEN, MINE, PRESETS, Board
from .render import Layout, render

__all__ = ["Board", "HIDDEN", "MINE", "PRESETS", "Layout", "render"]
