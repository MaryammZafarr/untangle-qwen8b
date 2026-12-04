"""Token pairs for fitting editors: every image token of a picture with the same square of its clean twin.

Activations are stored per scene as h[scene, version, token, width] (version 0 is the clean picture). A pair is a flat
index into that array; its clean twin is read from version 0 of the same scene, so the clean notes are never copied.
Clean tokens pair with themselves (leak exactly 0), which teaches an editor to leave clean pictures alone.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from untangle_qwen8b.data.squares import BACKGROUND, TYPE_NAMES
from untangle_qwen8b.settings import TOKENS

VERSIONS = 5
BLOCK = 8192


def load_scenes(folder: Path, layer: int, scene_ids: Iterable[int]) -> dict[str, np.ndarray]:
    """Activations of one layer for the given scenes (one file per scene), filled into one preallocated array."""
    ids = sorted(set(int(s) for s in scene_ids))
    assert ids, "no scenes asked for"
    h = types = None
    for i, scene_id in enumerate(ids):
        path = folder / f"scene_{scene_id:04d}.npz"
        assert path.exists(), f"no activations for scene {scene_id} in {folder}"
        with np.load(path) as saved:
            if h is None:
                h = np.empty((len(ids), *saved[f"h{layer}"].shape), np.float16)
                types = np.empty((len(ids), *saved["types"].shape), np.int8)
            h[i] = saved[f"h{layer}"]
            types[i] = saved["types"]
    return {"h": h, "types": types, "scene_id": np.array(ids)}


@dataclass
class Pairs:
    h: torch.Tensor
    types: torch.Tensor
    scene_ids: np.ndarray

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], device: torch.device | str) -> "Pairs":
        h = torch.from_numpy(arrays["h"]).to(device)
        assert h.shape[1:3] == (VERSIONS, TOKENS), f"activations have shape {tuple(h.shape)}"
        return cls(h, torch.from_numpy(arrays["types"].astype(np.int64)).to(device), arrays["scene_id"])

    @property
    def width(self) -> int:
        return self.h.shape[-1]

    def __len__(self) -> int:
        return self.h.shape[0] * VERSIONS * TOKENS

    def x(self, idx: torch.Tensor) -> torch.Tensor:
        return self.h.view(-1, self.width)[idx].float()

    def c(self, idx: torch.Tensor) -> torch.Tensor:
        return self.h[idx // (VERSIONS * TOKENS), 0, idx % TOKENS].float()

    def version(self, idx: torch.Tensor) -> torch.Tensor:
        return (idx // TOKENS) % VERSIONS

    def type(self, idx: torch.Tensor) -> torch.Tensor:
        return self.types.view(-1)[idx]

    def blocks(self, size: int = BLOCK, generator: torch.Generator | None = None) -> Iterator[torch.Tensor]:
        """All pair indices in blocks, in order or shuffled."""
        n = len(self)
        order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
        for block in order.split(size):
            yield block.to(self.h.device)


def normaliser(p: Pairs) -> tuple[torch.Tensor, float]:
    """RULES 9.3: the mean of the training tokens, and the scale that makes their mean centred norm sqrt(width)."""
    total = torch.zeros(p.width, dtype=torch.float64, device=p.h.device)
    for idx in p.blocks():
        total += p.x(idx).sum(0).double()
    mean = (total / len(p)).float()
    distance = sum(float((p.x(idx) - mean).norm(dim=-1).sum()) for idx in p.blocks()) / len(p)
    return mean, p.width ** 0.5 / distance


def type_weights(p: Pairs) -> torch.Tensor:
    """RULES 9.2: weights that give object, background and clutter squares one third each of the squared leak."""
    energy = torch.zeros(len(TYPE_NAMES), dtype=torch.float64, device=p.h.device)
    for idx in p.blocks():
        energy.index_add_(0, p.type(idx), (p.x(idx) - p.c(idx)).pow(2).sum(-1).double())
    assert (energy > 0).all(), f"every square type needs some leak, found {energy.tolist()}"
    return (energy.sum() / len(TYPE_NAMES) / energy).float()


def quiet_reference(p: Pairs) -> float:
    """Mean leak size on cluttered background tokens; a quiet editor's mean edit on clean tokens stays below 5% of it."""
    total, count = 0.0, 0
    for idx in p.blocks():
        pick = (p.version(idx) > 0) & (p.type(idx) == BACKGROUND)
        total += float((p.x(idx[pick]) - p.c(idx[pick])).norm(dim=-1).sum())
        count += int(pick.sum())
    return total / count


def leak_table(p: Pairs, version_names: list[str]) -> list[dict]:
    """Leak per version and square type, and each cell's share of the squared leak of the cluttered tokens."""
    sums: dict[tuple[int, int], list[float]] = {}
    for idx in p.blocks():
        x, c = p.x(idx), p.c(idx)
        leak = x - c
        energy = leak.pow(2).sum(-1)
        cos = torch.nn.functional.cosine_similarity(x, c, dim=-1)
        version, kind = p.version(idx), p.type(idx)
        for v in version.unique().tolist():
            for t in kind.unique().tolist():
                pick = (version == v) & (kind == t)
                if pick.any():
                    s = sums.setdefault((v, t), [0, 0.0, 0.0, 0.0])
                    s[0] += int(pick.sum())
                    s[1] += float(energy[pick].sum())
                    s[2] += float(leak[pick].norm(dim=-1).sum())
                    s[3] += float((1 - cos[pick]).sum())
    total = sum(s[1] for (v, _), s in sums.items() if v > 0)
    return [{"version": version_names[v], "type": TYPE_NAMES[t], "tokens": s[0], "mean_sq_leak": s[1] / s[0],
             "mean_leak": s[2] / s[0], "mean_one_minus_cos": s[3] / s[0], "energy_share": s[1] / total if v > 0 else 0.0}
            for (v, t), s in sorted(sums.items())]


def leak_loss(delta, p: Pairs, weights: torch.Tensor, scale: float) -> tuple[float, float]:
    """Weighted squared error of a predicted leak in the normalised space (averaged over the width), and the mean
    size of the edit on clean tokens in the model's own scale (rule 9.4)."""
    total = weight = clean_edit = 0.0
    clean_count = 0
    with torch.no_grad():
        for idx in p.blocks():
            x = p.x(idx)
            d = delta(x)
            w = weights[p.type(idx)]
            error = ((x - p.c(idx) - d) * scale).pow(2).sum(-1) / p.width
            total += float((w * error).sum())
            weight += float(w.sum())
            clean = p.version(idx) == 0
            clean_edit += float(d[clean].norm(dim=-1).sum())
            clean_count += int(clean.sum())
    return total / weight, clean_edit / clean_count
