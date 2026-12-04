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


class OnSquares(Editor):
    """Apply another editor on the chosen squares only (the untouched-only reference row of the test)."""

    def __init__(self, editor: Editor, squares: np.ndarray):
        self.editor = editor
        self.squares = torch.as_tensor(np.asarray(squares, bool))

    def __call__(self, notes: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        return torch.where(self.squares.to(notes.device)[:, None], self.editor(notes, clean), notes)


class DeltaEditor(Editor):
    """An editor that subtracts a predicted leak, computed in float32 and cast back to the notes' dtype.

    Its tensors live on the CPU; `on(device)` keeps one copy per device, so the same editor works on whichever GPU
    holds the edit layer.
    """

    def __init__(self, **tensors: torch.Tensor):
        self.tensors = {k: v.detach().cpu().float() for k, v in tensors.items()}
        self._placed: dict[torch.device, dict[str, torch.Tensor]] = {}

    def on(self, device: torch.device) -> dict[str, torch.Tensor]:
        if device not in self._placed:
            self._placed[device] = {k: v.to(device) for k, v in self.tensors.items()}
        return self._placed[device]

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, notes: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        h = notes.float()
        return (h - self.delta(h)).to(notes.dtype)


class NormMatchedRandom(DeltaEditor):
    """Control: moves every token exactly as far as another editor would, in a random direction seeded per picture."""

    def __init__(self, base: DeltaEditor, seed: int):
        super().__init__()
        self.base = base
        self.seed = seed

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        size = self.base.delta(h).norm(dim=-1, keepdim=True)
        generator = torch.Generator(device=h.device).manual_seed(self.seed)
        direction = torch.randn(h.shape, generator=generator, device=h.device, dtype=torch.float32)
        return direction / direction.norm(dim=-1, keepdim=True) * size


def picture_seed(scene_id: int, version_index: int) -> int:
    """The seed of a picture's random controls."""
    return scene_id * 100 + version_index
