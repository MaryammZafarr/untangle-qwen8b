"""Forward pre-hooks on the decoder layers: edit the image-token residual stream, or record it.

"The notes entering layer L" is the residual stream at the 256 image tokens as it enters decoder layer L. For L <= 2
it already includes Qwen3-VL's DeepStack additions from the earlier layers; DeepStack adds the picture's own vision
features again after layers 0, 1 and 2, so an edit at layer 2 or earlier is followed by one more such addition.

Every position or tensor is moved to the device of the layer that holds it, so the hooks work on a model split
over two GPUs.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

from untangle_qwen8b.editors.base import Editor
from untangle_qwen8b.model.load import decoder_layers


@dataclass(frozen=True)
class RowPlan:
    """What one batch row receives. Its source must be a plain row (no plan of its own).

    With an editor and a layer, the row carries its source's notes exactly before that layer (so it picks up no rounding
    of its own) and the edited notes at it. Without an editor, it carries its source's notes at every layer: the
    identity rows A (source: the cluttered row) and D (source: the clean row 0).
    """

    source: int
    editor: Editor | None = None
    layer: int | None = None

    def __post_init__(self):
        assert (self.editor is None) == (self.layer is None), "an editor needs a layer and a layer needs an editor"


def _hidden(args: tuple, kwargs: dict) -> torch.Tensor:
    return args[0] if args else kwargs["hidden_states"]


def _with_hidden(args: tuple, kwargs: dict, hidden: torch.Tensor) -> tuple[tuple, dict]:
    if args:
        return (hidden, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": hidden}


class EditHook:
    """Gives every planned row of a batch its source's image notes, changed by its editor at its layer.

    It acts only on the first pass over the prompt: decoding steps carry one token, and the engine switches it off for
    the pass that scores the correct answer from the cache.
    """

    def __init__(self, model, positions: torch.Tensor, plans: Sequence[RowPlan | None], keep: Iterable[int] = ()):
        for r, plan in enumerate(plans):
            if plan is not None:
                assert plans[plan.source] is None, f"row {r} takes its notes from row {plan.source}, which is not a plain row"
        self.model = model
        self.positions = positions
        self.plans = list(plans)
        self.keep = set(keep)
        self.kept: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.active = True
        self._handles = []

    def _rows_at(self, layer: int) -> list[tuple[int, RowPlan]]:
        return [(r, p) for r, p in enumerate(self.plans) if p is not None and (p.layer is None or layer <= p.layer)]

    def _make_hook(self, layer: int):
        def hook(module, args, kwargs):
            if not self.active:
                return None
            hidden = _hidden(args, kwargs)
            rows = self._rows_at(layer)
            if hidden.shape[1] == 1 or not rows:
                return None
            positions = self.positions.to(hidden.device)
            hidden = hidden.clone()
            for r, plan in rows:
                notes = hidden[plan.source, positions]
                if plan.layer is None or layer < plan.layer:
                    hidden[r, positions] = notes
                    continue
                clean = hidden[0, positions]
                out = plan.editor(notes, clean)
                assert out.shape == notes.shape and out.dtype == notes.dtype, "an editor must keep the shape and dtype of the notes"
                hidden[r, positions] = out
                if r in self.keep:
                    # kept on the layer's device, so the check can rerun the editor exactly where the hook ran it
                    self.kept[r] = (notes.detach().clone(), clean.detach().clone(), out.detach().clone())
            return _with_hidden(args, kwargs, hidden)
        return hook

    def __enter__(self) -> "EditHook":
        layers = decoder_layers(self.model)
        planned = [p for p in self.plans if p is not None]
        # nothing changes after the deepest edit, so later layers get no hook (identity rows need every layer)
        last = max((len(layers) - 1 if p.layer is None else p.layer) for p in planned) if planned else -1
        for i, layer in enumerate(layers):
            if i <= last:
                self._handles.append(layer.register_forward_pre_hook(self._make_hook(i), with_kwargs=True))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


class StopForward(Exception):
    """Raised by a stopping Capture once the deepest recorded layer is reached; the rest of the model is not needed."""


class Capture:
    """Records the image-token notes entering the chosen decoder layers, for every row, on the CPU.

    With stop=True it ends the forward pass after recording the deepest layer (use `record`).
    """

    def __init__(self, model, positions: torch.Tensor, layers: Iterable[int], stop: bool = False):
        self.model = model
        self.positions = positions
        self.layers = sorted(set(layers))
        self.stop = stop
        self.notes: dict[int, torch.Tensor] = {}
        self._handles = []

    def _make_hook(self, layer: int):
        def hook(module, args, kwargs):
            hidden = _hidden(args, kwargs)
            if hidden.shape[1] > 1:
                self.notes[layer] = hidden[:, self.positions.to(hidden.device)].detach().cpu().clone()
                if self.stop and layer == self.layers[-1]:
                    raise StopForward
            return None
        return hook

    def __enter__(self) -> "Capture":
        layers = decoder_layers(self.model)
        for i in self.layers:
            self._handles.append(layers[i].register_forward_pre_hook(self._make_hook(i), with_kwargs=True))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


class GradientAt:
    """Makes the residual entering the chosen layers part of the graph, so a backward pass leaves its gradient there.

    The model's weights are frozen, so the graph starts at the first chosen layer; deeper chosen layers keep their
    gradient with retain_grad.
    """

    def __init__(self, model, layers: Iterable[int]):
        self.model = model
        self.layers = sorted(set(layers))
        self.kept: dict[int, torch.Tensor] = {}
        self._handles = []

    def _make_hook(self, layer: int):
        def hook(module, args, kwargs):
            hidden = _hidden(args, kwargs)
            if layer == self.layers[0]:
                hidden = hidden.detach().requires_grad_(True)
                self.kept[layer] = hidden
                return _with_hidden(args, kwargs, hidden)
            hidden.retain_grad()
            self.kept[layer] = hidden
            return None
        return hook

    def __enter__(self) -> "GradientAt":
        layers = decoder_layers(self.model)
        for i in self.layers:
            self._handles.append(layers[i].register_forward_pre_hook(self._make_hook(i), with_kwargs=True))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


def record(model, inputs, positions: torch.Tensor, layers: Iterable[int]) -> dict[int, torch.Tensor]:
    """The image-token notes entering the chosen layers, running the model only as deep as needed."""
    capture = Capture(model, positions, layers, stop=True)
    with capture, torch.no_grad():
        try:
            model.model(**inputs)
        except StopForward:
            pass
    assert set(capture.notes) == set(capture.layers), "a chosen layer was not reached"
    return capture.notes
