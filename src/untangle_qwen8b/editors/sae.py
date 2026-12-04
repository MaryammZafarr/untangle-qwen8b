"""The autoencoders of rule 9.6, trained in the normalised space (x = (h - mean) * scale).

Partitioned SAE v2: one encoder whose slots split into a task block (TopK, k = 32, ReLU after TopK) and a clutter
block (ReLU with an L1 penalty, no fixed k); one decoder with unit-norm columns; the encoder starts as the decoder
transposed. For a pair (x, c) = (cluttered or clean token, its clean twin):

    L = |c - D_t z_t(c)|^2 + w_type |(x - c) - D_c z_c(x)|^2 + l1 sum(z_c(x)) + lam_inv |z_t(x) - sg z_t(c)|^2 + lam_aux AuxK

with every squared term averaged over the width. AuxK rebuilds the error of the clean notes from the 512 strongest
dead task slots (dead: no firing in the last 100 batches). lam_inv is 0 for the first 10% of the most steps (50
epochs), then rises linearly to 1 over the next 10%.

Plain SAE: the task block alone, rebuilding every token it is given (clean and cluttered), with AuxK.

The edit switches off chosen slots, keeping the share alpha of each (rule 9.1):
    h' = h - (1 / scale) * sum over switched-off slots of (1 - alpha) z_i d_i
so with nothing switched off h' = h exactly.
"""

import copy
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch

from untangle_qwen8b.data.squares import TYPE_NAMES
from untangle_qwen8b.editors.base import DeltaEditor
from untangle_qwen8b.editors.pairs import Pairs, leak_loss
from untangle_qwen8b.settings import PROTOCOL


@dataclass(frozen=True)
class Setting:
    name: str
    task: int
    clutter: int
    l1: float

    @property
    def partitioned(self) -> bool:
        return self.clutter > 0


def grid(task: int, plain_sizes: Sequence[int]) -> list[Setting]:
    """The rule 9.6 grid at L1, ordered so two workers get a similar load."""
    out = [Setting(f"part{c}_{l1:g}", task, c, l1) for l1 in PROTOCOL.l1_grid for c in PROTOCOL.clutter_sizes]
    return out + [Setting(f"plain{t}", t, 0, 0.0) for t in plain_sizes]


class SAE(torch.nn.Module):
    def __init__(self, width: int, task: int, clutter: int = 0, k: int = PROTOCOL.sae_k):
        super().__init__()
        self.task, self.clutter, self.k = task, clutter, k
        decoder = torch.randn(width, task + clutter)
        decoder = decoder / decoder.norm(dim=0, keepdim=True)
        self.decoder = torch.nn.Parameter(decoder)
        self.encoder = torch.nn.Parameter(decoder.T.clone())
        self.enc_bias = torch.nn.Parameter(torch.zeros(task + clutter))
        # the normalised data have mean 0, so the decoder bias starts at the data mean
        self.dec_bias = torch.nn.Parameter(torch.zeros(width))

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.dec_bias) @ self.encoder.T + self.enc_bias

    def codes(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Task code (TopK then ReLU), clutter code (ReLU), and the pre-activations."""
        a = self.pre(x)
        top = a[:, :self.task].topk(self.k, dim=-1)
        task = torch.zeros_like(a[:, :self.task]).scatter(1, top.indices, top.values.relu())
        return task, a[:, self.task:].relu(), a

    def task_out(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.decoder[:, :self.task].T + self.dec_bias

    def clutter_out(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.decoder[:, self.task:].T

    def unit_columns(self) -> None:
        with torch.no_grad():
            self.decoder /= self.decoder.norm(dim=0, keepdim=True)


class SharedSAE:
    """One autoencoder with its normalisation, placed once per device and shared by every edit that uses it."""

    def __init__(self, sae: SAE, mean: torch.Tensor, scale: float):
        self.sae = sae.eval()
        self.mean = mean
        self.scale = scale
        self._placed: dict[torch.device, tuple[SAE, torch.Tensor]] = {}

    def on(self, device: torch.device) -> tuple[SAE, torch.Tensor]:
        if device not in self._placed:
            here = next(self.sae.parameters()).device
            sae = self.sae if here == device else copy.deepcopy(self.sae).to(device)
            self._placed[device] = (sae, self.mean.to(device))
        return self._placed[device]

    def code(self, h: torch.Tensor) -> torch.Tensor:
        """The whole code (task then clutter slots) of raw notes."""
        sae, mean = self.on(h.device)
        task, clutter, _ = sae.codes((h - mean) * self.scale)
        return torch.cat([task, clutter], 1)

    @property
    def task(self) -> int:
        return self.sae.task

    @property
    def clutter(self) -> int:
        return self.sae.clutter


class SlotEdit(DeltaEditor):
    """Switch off the given slots (indices over the whole code), keeping the share alpha of each."""

    def __init__(self, shared: SharedSAE, slots: Sequence[int], alpha: float):
        super().__init__()
        self.shared = shared
        self.slots = torch.as_tensor(list(slots), dtype=torch.long)
        self.alpha = alpha

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        if len(self.slots) == 0:
            return torch.zeros_like(h)
        sae, _ = self.shared.on(h.device)
        slots = self.slots.to(h.device)
        with torch.no_grad():
            z = self.shared.code(h)[:, slots]
            return ((1 - self.alpha) * z) @ sae.decoder[:, slots].T / self.shared.scale


def clutter_slots(sae: SAE) -> range:
    return range(sae.task, sae.task + sae.clutter)


def aux_loss(sae: SAE, a: torch.Tensor, error: torch.Tensor, dead: torch.Tensor) -> torch.Tensor:
    n = int(dead.sum())
    if n == 0:
        return torch.zeros(len(a), device=a.device)
    pre = a[:, :sae.task].masked_fill(~dead, float("-inf"))
    top = pre.topk(min(PROTOCOL.aux_k, n), dim=-1)
    z = torch.zeros_like(pre).scatter(1, top.indices, top.values.relu())
    return (error - z @ sae.decoder[:, :sae.task].T).pow(2).sum(-1) / error.shape[1]


def batch_loss(sae: SAE, x: torch.Tensor, c: torch.Tensor, w: torch.Tensor, l1: float, lam_inv: float,
               dead: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The loss of one batch of pairs, and which task slots fired in it."""
    width = x.shape[1]
    if not sae.clutter:
        task, _, a = sae.codes(x)
        error = x - sae.task_out(task)
        loss = error.pow(2).sum(-1) / width + PROTOCOL.lambda_aux * aux_loss(sae, a, error.detach(), dead)
        return loss.mean(), (task > 0).any(0)
    task_c, _, a_c = sae.codes(c)
    task_x, clutter_x, _ = sae.codes(x)
    error = c - sae.task_out(task_c)
    leak = (x - c - sae.clutter_out(clutter_x)).pow(2).sum(-1) / width
    inv = (task_x - task_c.detach()).pow(2).sum(-1) / width
    loss = (error.pow(2).sum(-1) / width + w * leak + l1 * clutter_x.sum(-1) + lam_inv * inv
            + PROTOCOL.lambda_aux * aux_loss(sae, a_c, error.detach(), dead))
    return loss.mean(), (task_c > 0).any(0) | (task_x > 0).any(0)


def rebuild_error(sae: SAE, p: Pairs, mean: torch.Tensor, scale: float) -> float:
    """Mean squared rebuild error per width of every token (the plain SAE's validation number)."""
    total = 0.0
    with torch.no_grad():
        for idx in p.blocks():
            x = (p.x(idx) - mean) * scale
            task, _, _ = sae.codes(x)
            total += float((x - sae.task_out(task)).pow(2).sum())
    return total / len(p) / p.width


def score(sae: SAE, val: Pairs, weights: torch.Tensor, mean: torch.Tensor, scale: float) -> float:
    """Early stopping and the choice: the leak loss of the full clutter edit, or the plain SAE's rebuild error."""
    if sae.clutter:
        return leak_loss(SlotEdit(SharedSAE(sae, mean, scale), clutter_slots(sae), 0.0).delta, val, weights, scale)[0]
    return rebuild_error(sae, val, mean, scale)


def train(p: Pairs, weights: torch.Tensor, val: Pairs | None, mean: torch.Tensor, scale: float, setting: Setting,
          epochs: int | None = None, seed: int = PROTOCOL.seed) -> tuple[SAE, int, list[float]]:
    """Train with early stopping on validation, or for exactly `epochs` epochs (no validation then)."""
    device = p.h.device
    torch.manual_seed(seed)
    sae = SAE(p.width, setting.task, setting.clutter).to(device)
    optimiser = torch.optim.Adam(sae.parameters(), lr=PROTOCOL.sae_lr)
    generator = torch.Generator().manual_seed(seed)
    mean = mean.to(device)
    steps_per_epoch = math.ceil(len(p) / PROTOCOL.batch)
    warmup = PROTOCOL.inv_warmup * steps_per_epoch * PROTOCOL.max_epochs
    since = torch.zeros(setting.task, device=device)
    best = (float("inf"), 0, None)
    history: list[float] = []
    step = 0
    for epoch in range(1, (PROTOCOL.max_epochs if epochs is None else epochs) + 1):
        sae.train()
        for idx in p.blocks(PROTOCOL.batch, generator):
            x = (p.x(idx) - mean) * scale
            c = (p.c(idx) - mean) * scale
            lam_inv = PROTOCOL.lambda_inv * min(max((step - warmup) / warmup, 0.0), 1.0) if warmup > 0 else PROTOCOL.lambda_inv
            loss, fired = batch_loss(sae, x, c, weights[p.type(idx)], setting.l1, lam_inv, since >= PROTOCOL.dead_steps)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            sae.unit_columns()
            since += 1
            since[fired] = 0
            step += 1
        sae.eval()
        if epochs is not None:
            continue
        value = score(sae, val, weights, mean, scale)
        history.append(value)
        if value < best[0]:
            best = (value, epoch, copy.deepcopy(sae.state_dict()))
        if epoch - best[1] >= PROTOCOL.patience:
            break
    if epochs is None:
        sae.load_state_dict(best[2])
        epochs = best[1]
    return sae, epochs, history


def slot_means(sae: SAE, p: Pairs, mean: torch.Tensor, scale: float) -> dict[str, torch.Tensor]:
    """Mean activation of every slot on the tokens of cluttered pictures and on those of clean pictures."""
    sums = {"cluttered": 0.0, "clean": 0.0}
    counts = {"cluttered": 0, "clean": 0}
    with torch.no_grad():
        for idx in p.blocks():
            task, clutter, _ = sae.codes((p.x(idx) - mean) * scale)
            z = torch.cat([task, clutter], 1)
            clean = p.version(idx) == 0
            sums["clean"] = sums["clean"] + z[clean].sum(0)
            sums["cluttered"] = sums["cluttered"] + z[~clean].sum(0)
            counts["clean"] += int(clean.sum())
            counts["cluttered"] += int((~clean).sum())
    return {k: (sums[k] / counts[k]).cpu() for k in sums}


def twin_gap(sae: SAE, p: Pairs, mean: torch.Tensor, scale: float) -> torch.Tensor:
    """Rule 9.9: mean activation on cluttered tokens minus on their clean twins, per slot (ranks plain SAE features)."""
    total = torch.zeros(sae.task + sae.clutter, device=p.h.device)
    count = 0
    with torch.no_grad():
        for idx in p.blocks():
            idx = idx[p.version(idx) > 0]
            zx = torch.cat(sae.codes((p.x(idx) - mean) * scale)[:2], 1)
            zc = torch.cat(sae.codes((p.c(idx) - mean) * scale)[:2], 1)
            total += (zx - zc).sum(0)
            count += len(idx)
    return (total / count).cpu()


def describe(sae: SAE, val: Pairs, weights: torch.Tensor, mean: torch.Tensor, scale: float) -> dict:
    """Validation numbers of one autoencoder for the grid table."""
    width = val.width
    sums = dict.fromkeys(["clean_error", "clean_size", "clean_l1", "clean_active", "cluttered_l1"], 0.0)
    left = {t: [0.0, 0.0] for t in range(len(TYPE_NAMES))}
    fired = torch.zeros(sae.task + sae.clutter, dtype=torch.bool, device=val.h.device)
    n_clean = n_cluttered = 0
    with torch.no_grad():
        for idx in val.blocks():
            x = (val.x(idx) - mean) * scale
            c = (val.c(idx) - mean) * scale
            task, clutter, _ = sae.codes(x)
            fired |= (torch.cat([task, clutter], 1) > 0).any(0)
            clean = val.version(idx) == 0
            n_clean += int(clean.sum())
            n_cluttered += int((~clean).sum())
            sums["clean_error"] += float((x - sae.task_out(task))[clean].pow(2).sum())
            sums["clean_size"] += float(x[clean].pow(2).sum())
            if sae.clutter:
                sums["clean_l1"] += float(clutter[clean].sum())
                sums["clean_active"] += float((clutter[clean] > 0).any(1).sum())
                sums["cluttered_l1"] += float(clutter[~clean].sum())
                truth = x - c
                rest = truth - sae.clutter_out(clutter)
                for t in left:
                    pick = (~clean) & (val.type(idx) == t)
                    left[t][0] += float(rest[pick].pow(2).sum())
                    left[t][1] += float(truth[pick].pow(2).sum())
    out = {"val_score": score(sae, val, weights, mean, scale), "clean_error": sums["clean_error"] / n_clean / width,
           "clean_left": sums["clean_error"] / sums["clean_size"], "dead_task": float((~fired[:sae.task]).float().mean())}
    if sae.clutter:
        loss, clean_edit = leak_loss(SlotEdit(SharedSAE(sae, mean, scale), clutter_slots(sae), 0.0).delta, val, weights, scale)
        out.update({"val_leak_loss": loss, "clean_edit": clean_edit, "dead_clutter": float((~fired[sae.task:]).float().mean()),
                    "clutter_l1_clean": sums["clean_l1"] / n_clean, "clutter_active_clean": sums["clean_active"] / n_clean,
                    "clutter_l1_cluttered": sums["cluttered_l1"] / n_cluttered})
        for t, (rest, total) in left.items():
            out[f"leak_explained_{TYPE_NAMES[t]}"] = 1 - rest / total if total > 0 else float("nan")
    return out


def state(sae: SAE, mean: torch.Tensor, scale: float, setting: Setting, epochs: int) -> dict:
    return {"kind": "sae", "setting": asdict(setting), "epochs": epochs, "k": sae.k,
            "weights": {k: v.detach().cpu() for k, v in sae.state_dict().items()}, "mean": mean.detach().cpu(), "scale": scale}


def load(path) -> tuple[SAE, dict]:
    saved = torch.load(path, weights_only=True)
    assert saved["kind"] == "sae", f"{path} is not an autoencoder"
    setting = saved["setting"]
    sae = SAE(saved["mean"].shape[0], setting["task"], setting["clutter"], saved["k"])
    sae.load_state_dict(saved["weights"])
    return sae.eval(), saved
