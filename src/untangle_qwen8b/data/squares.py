"""Square masks: which of the 256 image tokens hold clutter, target objects or plain background.

Image token t covers the 32 px square in grid row t // 16 and column t % 16 (tested against the processor).
Definitions (team Part 1, RULES 9.2):
  clutter    any pixel of the square differs from the clean twin
  untouched  every pixel equals the clean twin
  object     untouched and overlapping a target's bounding box
  background the other untouched squares
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from untangle_qwen8b.settings import GRID, IMAGE_SIZE, SQUARE

OBJECT, BACKGROUND, CLUTTER = 0, 1, 2
TYPE_NAMES = ("object", "background", "clutter")


@dataclass(frozen=True)
class SquareMasks:
    clutter: np.ndarray
    object: np.ndarray
    background: np.ndarray

    @property
    def untouched(self) -> np.ndarray:
        return ~self.clutter

    def types(self) -> np.ndarray:
        """One code per token: OBJECT, BACKGROUND or CLUTTER."""
        out = np.full(GRID * GRID, BACKGROUND, np.int8)
        out[self.object] = OBJECT
        out[self.clutter] = CLUTTER
        return out

    def counts(self) -> dict[str, int]:
        return {"n_object": int(self.object.sum()), "n_background": int(self.background.sum()), "n_clutter": int(self.clutter.sum())}


def changed_squares(clean: np.ndarray, image: np.ndarray) -> np.ndarray:
    """True for every square where at least one pixel differs."""
    assert clean.shape == image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3), f"pictures must be {IMAGE_SIZE} px RGB"
    differs = (clean != image).any(axis=2)
    return differs.reshape(GRID, SQUARE, GRID, SQUARE).any(axis=(1, 3)).reshape(-1)


def box_squares(bbox: Sequence[float]) -> np.ndarray:
    """True for every square that overlaps a bounding box [x0, y0, x1, y1].

    Both box edges count as inside, as in the team's Part 1 masks, so mask counts stay comparable with Part 1.
    """
    x0, y0, x1, y1 = bbox
    start = np.arange(GRID) * SQUARE
    end = start + SQUARE - 1
    rows = (start <= y1) & (end >= y0)
    cols = (start <= x1) & (end >= x0)
    return (rows[:, None] & cols[None, :]).reshape(-1)


def square_masks(clean: np.ndarray, image: np.ndarray, objects: Sequence[dict[str, Any]]) -> SquareMasks:
    clutter = changed_squares(clean, image)
    targets = np.zeros(GRID * GRID, bool)
    for o in objects:
        if o["role"] == "target":
            targets |= box_squares(o["bbox"])
    return SquareMasks(clutter=clutter, object=targets & ~clutter, background=~targets & ~clutter)
