"""Save and load fitted editors as plain tensors (torch.load with weights_only)."""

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
    elif isinstance(editor, MLP):
        state = {"kind": "mlp", **editor.tensors, "scale": editor.scale, "net": editor.net.state_dict()}
    else:
        state = {"kind": editor.kind, **editor.state()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**state, "meta": meta}, path)


def load(path: Path) -> DeltaEditor:
    state = torch.load(path, weights_only=True)
    kind = state["kind"]
    if kind == "ablate":
        return Ablate(state["directions"], state["clean_mean"])
    if kind == "ridge":
        return Ridge(state["weight"], state["bias"], state["mean"], state["scale"])
    if kind == "mlp":
        net = network(state["mean"].shape[0], state["net"]["0.weight"].shape[0])
        net.load_state_dict(state["net"])
        return MLP(net, state["mean"], state["scale"])
    # the autoencoders register their own loader
    from untangle_qwen8b.editors import sae

    assert kind == "sae", f"unknown editor kind {kind!r} in {path}"
    return sae.from_state(state)
