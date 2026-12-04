"""The linear editors of rule 9.5. Both see only the cluttered notes and predict the leak to subtract.

(a) Ablate: the top-k directions of the weighted leak (second moment of x - c, so its mean direction counts too)
    are set to the clean mean: h - U U^T (h - mean_clean).
(b) Ridge: a reduced-rank ridge regression of the normalised leak on the normalised notes: h - (W x + b) / s.
"""

import torch

from untangle_qwen8b.editors.base import DeltaEditor
from untangle_qwen8b.editors.pairs import Pairs
from untangle_qwen8b.settings import PROTOCOL


class Ablate(DeltaEditor):
    def __init__(self, directions: torch.Tensor, clean_mean: torch.Tensor):
        super().__init__(directions=directions, clean_mean=clean_mean)

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        t = self.on(h.device)
        return ((h - t["clean_mean"]) @ t["directions"]) @ t["directions"].T


class Ridge(DeltaEditor):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, mean: torch.Tensor, scale: float):
        super().__init__(weight=weight, bias=bias, mean=mean)
        self.scale = scale

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        t = self.on(h.device)
        x = (h - t["mean"]) * self.scale
        return (x @ t["weight"].T + t["bias"]) / self.scale


def fit_ablate(p: Pairs, weights: torch.Tensor, ks=PROTOCOL.ablate_k) -> list[tuple[str, Ablate]]:
    d = p.width
    moment = torch.zeros(d, d, dtype=torch.float64, device=p.h.device)
    clean_sum = torch.zeros(d, dtype=torch.float64, device=p.h.device)
    clean_count = 0
    for idx in p.blocks():
        leak = p.x(idx) - p.c(idx)
        moment += (leak.T @ (leak * weights[p.type(idx)][:, None])).double()
        clean = p.version(idx) == 0
        clean_sum += p.x(idx[clean]).sum(0).double()
        clean_count += int(clean.sum())
    _, vectors = torch.linalg.eigh(moment)
    # eigh sorts ascending, so the top directions are the last columns
    top = vectors.flip(1).float()
    clean_mean = (clean_sum / clean_count).float()
    return [(f"k={k}", Ablate(top[:, :k].contiguous(), clean_mean)) for k in ks if k <= d]


def fit_ridge(p: Pairs, weights: torch.Tensor, mean: torch.Tensor, scale: float,
              ranks=PROTOCOL.ridge_ranks, strengths=PROTOCOL.ridge_strengths) -> list[tuple[str, Ridge]]:
    d = p.width
    f64 = {"dtype": torch.float64, "device": p.h.device}
    w_sum = 0.0
    sx, sy = torch.zeros(d, **f64), torch.zeros(d, **f64)
    sxx, syx = torch.zeros(d, d, **f64), torch.zeros(d, d, **f64)
    for idx in p.blocks():
        x_raw = p.x(idx)
        x = (x_raw - mean) * scale
        y = (x_raw - p.c(idx)) * scale
        w = weights[p.type(idx)][:, None]
        w_sum += float(w.sum())
        sx += (x * w).sum(0).double()
        sy += (y * w).sum(0).double()
        sxx += (x.T @ (x * w)).double()
        syx += (y.T @ (x * w)).double()
    x_bar, y_bar = sx / w_sum, sy / w_sum
    gram = sxx / w_sum - torch.outer(x_bar, x_bar)
    cross = syx / w_sum - torch.outer(y_bar, x_bar)
    out = []
    for strength in strengths:
        # the strength is a share of the mean variance of the normalised notes
        ridge = gram + strength * torch.trace(gram) / d * torch.eye(d, **f64)
        full = torch.linalg.solve(ridge, cross.T).T
        # keep the output directions that carry most of the fitted leak
        _, vectors = torch.linalg.eigh(full @ gram @ full.T)
        vectors = vectors.flip(1)
        for rank in ranks:
            if rank > d:
                continue
            v = vectors[:, :rank]
            weight = v @ (v.T @ full)
            bias = y_bar - weight @ x_bar
            out.append((f"rank={rank} strength={strength:g}", Ridge(weight.float(), bias.float(), mean, scale)))
    return out
