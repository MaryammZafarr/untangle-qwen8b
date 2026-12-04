"""The editor interface and the editors that need no training.

An editor receives the 256 image-token notes of one row at the edit layer, and the notes of the clean picture
(batch row 0) at the same layer. It returns new notes with the same shape and dtype. Only the oracle-type editors
read the clean notes; a deployable editor must ignore them.
"""

import numpy as np
import torch


class Editor:
    def __call__(self, notes: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Nothing(Editor):
    """Changes nothing, so its row must equal the plain row exactly."""

    def __call__(self, notes: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        return notes


class Oracle(Editor):
    """Gives every image token its clean twin: the best any edit at this layer can do."""

    def __call__(self, notes: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        return clean


class CleanSwap(Editor):
    """Gives the chosen squares their clean notes (the ceiling rows: untouched squares only, or all 256)."""

    def __init__(self, squares: np.ndarray):
        self.squares = torch.as_tensor(np.asarray(squares, bool))

    def __call__(self, notes: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        pick = self.squares.to(notes.device)[:, None]
        return torch.where(pick, clean, notes)


class DeltaEditor(Editor):
    """An editor that subtracts a predicted leak, computed in float32 and cast back to the notes' dtype."""

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, notes: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        h = notes.float()
        return (h - self.delta(h)).to(notes.dtype)
