"""Save and load the fitted cheap editors as plain tensors (torch.load with weights_only).

Autoencoders are saved by `editors.sae.state` and wrapped as a SlotEdit for each row that switches slots off.
"""

from pathlib import Path

import torch

from untangle_qwen8b.editors.base import DeltaEditor
from untangle_qwen8b.editors.linear import Ablate, Ridge
from untangle_qwen8b.editors.mlp import MLP, network


def save(editor: DeltaEditor, path: Path, **meta) -> None:
    if isinstance(editor, Ablate):
        state = {"kind": "ablate", **editor.tensors}
    elif isinstance(editor, Ridge):
        state = {"kind": "ridge", **editor.tensors, "scale": editor.scale}
    else:
        assert isinstance(editor, MLP), f"cannot save a {type(editor).__name__}"
        state = {"kind": "mlp", **editor.tensors, "scale": editor.scale, "net": editor.net.state_dict()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**state, "meta": meta}, path)


def load(path: Path) -> DeltaEditor:
    state = torch.load(path, weights_only=True)
    kind = state["kind"]
    if kind == "ablate":
        return Ablate(state["directions"], state["clean_mean"])
    if kind == "ridge":
        return Ridge(state["weight"], state["bias"], state["mean"], state["scale"])
    assert kind == "mlp", f"unknown editor kind {kind!r} in {path}"
    net = network(state["mean"].shape[0], state["net"]["0.weight"].shape[0])
    net.load_state_dict(state["net"])
    return MLP(net, state["mean"], state["scale"])
