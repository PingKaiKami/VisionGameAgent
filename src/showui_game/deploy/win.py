"""Win32 window helpers (adapted from VisionChessAgent window.py): DPI awareness, the foreground
window, finding a window by title, its client area in screen pixels, and the cursor position."""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass

from .geometry import Region


def enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass


@dataclass(frozen=True)
class WindowInfo:
    handle: int
    title: str
    region: Region  # whole window (with frame)


def _title(handle: int) -> str:
    user32 = ctypes.windll.user32
    n = user32.GetWindowTextLengthW(handle)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(handle, buf, n + 1)
    return buf.value


def _window_region(handle: int) -> Region:
    rect = wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(handle, ctypes.byref(rect)):
        raise RuntimeError("Unable to read window bounds")
    return Region(rect.left, rect.top, max(1, rect.right - rect.left), max(1, rect.bottom - rect.top))


def get_foreground_window() -> WindowInfo:
    if sys.platform != "win32":
        raise RuntimeError("Window inspection is only supported on Windows")
    enable_dpi_awareness()
    handle = ctypes.windll.user32.GetForegroundWindow()
    if not handle:
        raise RuntimeError("No foreground window")
    return WindowInfo(handle, _title(handle), _window_region(handle))


def find_window(title: str) -> int | None:
    enable_dpi_awareness()
    handle = ctypes.windll.user32.FindWindowW(None, title)
    return handle or None


def client_region(handle: int) -> Region:
    """The window's client area (no title bar or border) in screen pixels."""
    enable_dpi_awareness()
    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    if not user32.GetClientRect(handle, ctypes.byref(rect)):
        raise RuntimeError("Unable to read client area")
    origin = wintypes.POINT(0, 0)
    user32.ClientToScreen(handle, ctypes.byref(origin))
    return Region(origin.x, origin.y, max(1, rect.right), max(1, rect.bottom))


def cursor_pos() -> tuple[int, int]:
    enable_dpi_awareness()
    p = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def screen_size() -> tuple[int, int]:
    enable_dpi_awareness()
    u = ctypes.windll.user32
    return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
