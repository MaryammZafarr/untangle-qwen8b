"""Rule 9.7: rank clutter slots by attribution, the first-order gain in log p of the correct answer from removing them.

Removing clutter slot i at layer L moves image token t by -z_i(t) d_i / s (raw scale), so to first order

    gain_i = -(1 / s) * sum_t z_i(t) * (g_t . d_i),     g_t = d log p / d h_t at the residual entering L.

The gradient runs through the float16 model with the log p scaled by 1,024 (unscaled if that overflows), one picture
per pass.
"""

from collections.abc import Sequence

import torch
from transformers import BatchFeature

from untangle_qwen8b.editors.sae import SharedSAE
from untangle_qwen8b.model.engine import with_answer
from untangle_qwen8b.model.hooks import GradientAt

SCALES = (1024.0, 1.0)


def attribution(model, inputs: BatchFeature, positions: torch.Tensor, continuation: Sequence[int],
                saes: dict[int, SharedSAE]) -> tuple[dict[int, torch.Tensor], float, bool]:
    """Gain per clutter slot at each layer, the log p of the correct answer, and whether the gradient stayed finite."""
    gold = torch.tensor(continuation, device=inputs["input_ids"].device)
    for factor in SCALES:
        grads = GradientAt(model, saes)
        with grads, torch.enable_grad():
            logits = model(**with_answer(inputs, continuation), use_cache=False, logits_to_keep=len(continuation) + 1).logits[:, :-1]
            logp = torch.log_softmax(logits.float(), -1)[0].gather(-1, gold.to(logits.device)[:, None]).sum()
            (logp * factor).backward()
        g = {layer: grads.kept[layer].grad[0, positions.to(grads.kept[layer].device)].float() / factor for layer in saes}
        finite = all(bool(torch.isfinite(v).all()) for v in g.values())
        if finite:
            break
    gains = {}
    with torch.no_grad():
        for layer, shared in saes.items():
            h = grads.kept[layer][0, positions.to(grads.kept[layer].device)].detach().float()
            sae, _ = shared.on(h.device)
            clutter = shared.code(h)[:, sae.task:]
            gains[layer] = (-(clutter * (g[layer] @ sae.decoder[:, sae.task:])).sum(0) / shared.scale).cpu()
    return gains, float(logp.detach()), finite
