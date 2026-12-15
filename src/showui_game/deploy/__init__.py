"""Screen deployment layer (RQ4): window lookup, screen capture, safety guard and mouse input.

geometry.py, win.py, capture.py, safety.py and input_controller.py are adapted from the author's
VisionChessAgent (D:/VisionChessAgent, src/game_agent/, MIT licence). Changes: windows are looked up
by title and the client area is used; safety adds a corner abort, a user-interference check and
a cap on clicks; input is click-only.
"""
from .geometry import Region
from .safety import SafetyError, SafetyGuard

__all__ = ["Region", "SafetyError", "SafetyGuard"]
