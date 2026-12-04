"""The MLP denoiser of rule 9.5: width -> 2048 -> width, predicting the normalised leak from the normalised notes.

Its last layer starts at zero, so it starts as no edit. Trained with Adam on the weighted leak loss, with early
stopping on the validation leak loss (patience 3, at most 50 epochs) or for a fixed number of epochs (the test).
"""

import copy

import torch

from untangle_qwen8b.editors.base import DeltaEditor
from untangle_qwen8b.editors.pairs import Pairs, leak_loss
from untangle_qwen8b.settings import PROTOCOL


def network(width: int, hidden: int = PROTOCOL.mlp_hidden) -> torch.nn.Sequential:
    net = torch.nn.Sequential(torch.nn.Linear(width, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, width))
    torch.nn.init.zeros_(net[2].weight)
    torch.nn.init.zeros_(net[2].bias)
    return net


class MLP(DeltaEditor):
    def __init__(self, net: torch.nn.Sequential, mean: torch.Tensor, scale: float):
        super().__init__(mean=mean)
        self.net = copy.deepcopy(net).cpu().float().eval()
        self.scale = scale
        self._nets: dict[torch.device, torch.nn.Sequential] = {}

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        if h.device not in self._nets:
            self._nets[h.device] = copy.deepcopy(self.net).to(h.device)
        return self._nets[h.device]((h - self.on(h.device)["mean"]) * self.scale) / self.scale


def fit_mlp(p: Pairs, weights: torch.Tensor, val: Pairs | None, val_weights: torch.Tensor | None, mean: torch.Tensor,
            scale: float, epochs: int | None = None, seed: int = PROTOCOL.seed) -> tuple[MLP, int, list[float]]:
    """Train with early stopping on validation, or for exactly `epochs` epochs when given (no validation then)."""
    torch.manual_seed(seed)
    net = network(p.width).to(p.h.device)
    optimiser = torch.optim.Adam(net.parameters(), lr=PROTOCOL.mlp_lr)
    generator = torch.Generator().manual_seed(seed)
    mean = mean.to(p.h.device)
    best = (float("inf"), 0, copy.deepcopy(net.state_dict()))
    history: list[float] = []
    for epoch in range(1, (PROTOCOL.max_epochs if epochs is None else epochs) + 1):
        net.train()
        for idx in p.blocks(PROTOCOL.batch, generator):
            x_raw = p.x(idx)
            y = (x_raw - p.c(idx)) * scale
            w = weights[p.type(idx)]
            loss = (w * (net((x_raw - mean) * scale) - y).pow(2).sum(-1)).sum() / w.sum() / p.width
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        net.eval()
        if epochs is not None:
            continue
        with torch.no_grad():
            score, _ = leak_loss(lambda h: net((h - mean) * scale) / scale, val, val_weights, scale)
        history.append(score)
        if score < best[0]:
            best = (score, epoch, copy.deepcopy(net.state_dict()))
        if epoch - best[1] >= PROTOCOL.patience:
            break
    if epochs is None:
        net.load_state_dict(best[2])
        epochs = best[1]
    return MLP(net, mean, scale), epochs, history
