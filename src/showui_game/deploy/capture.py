"""Screen capture of a region (adapted from VisionChessAgent capture.py). Pixels only: nothing is
read from the game process."""
from __future__ import annotations

from PIL import Image

from .geometry import Region
from .win import enable_dpi_awareness


class ScreenCapture:
    def __init__(self):
        import mss

        enable_dpi_awareness()
        self._grabber = mss.mss()

    def grab(self, region: Region) -> Image.Image:
        shot = self._grabber.grab(region.as_mss_monitor())
        return Image.frombytes("RGB", shot.size, shot.rgb)

    def close(self) -> None:
        self._grabber.close()
