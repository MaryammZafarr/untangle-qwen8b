"""Answer pictures with editors put into the model at the edit layer, for one named set of rows.

Row sets (validation scenes):
  editors  stage 2: nothing, oracle, lin_a, lin_b, mlp and the MLP-sized random edit, in one 8-row batch per
           cluttered picture (the ceiling's batch size, so the oracle row can be compared with it exactly)
  sweep    stage 3 (rule 9.8): every k x alpha x layer edit of the chosen partitioned SAE; the first 8-row batch holds
           both oracle rows, the rest follow in a second batch with the plain rows again as sources
Clean pictures get their own batch, edited from row 0, so "clean pictures do not get worse" can be read.
On the first pictures of the run every edit row is checked: the edit inside the model must equal the editor rerun on
the same notes (exact); the gap to the saved activations is reported.
"""

import numpy as np
import torch

from untangle_qwen8b.editors import sae as autoencoder
from untangle_qwen8b.editors import store
from untangle_qwen8b.editors.base import Editor, NormMatchedRandom, Nothing, Oracle, picture_seed
from untangle_qwen8b.editors.sae import SharedSAE, SlotEdit
from untangle_qwen8b.model import engine
from untangle_qwen8b.model.hooks import RowPlan
from untangle_qwen8b.settings import PROTOCOL
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.acts import scene_file
from untangle_qwen8b.stages.fit_sae import layer_folder
from untangle_qwen8b.stages.ranking import ranked

Rows = tuple[list[str], list[RowPlan | None]]
PLAIN = ("clean", "cluttered")


def with_plain(batch: common.PictureBatch, named: list[tuple[str, Editor, int]]) -> Rows:
    """Plain rows first (clean, then the picture itself when cluttered), then the edited rows."""
    if batch.picture.version == "clean":
        return ["clean"] + [n for n, _, _ in named], [None] + [RowPlan(0, e, layer) for _, e, layer in named]
    return list(PLAIN) + [n for n, _, _ in named], [None, None] + [RowPlan(1, e, layer) for _, e, layer in named]


class EditorRows:
    splits = ("validation",)

    def __init__(self, model: str):
        self.layer = common.chosen_layers(model)[0]
        folder = common.stage_folder("editors", model) / f"layer{self.layer}"
        self.editors = {f: store.load(folder / f"{f}.pt") for f in ("lin_a", "lin_b", "mlp")}

    def batches(self, batch: common.PictureBatch) -> list[Rows]:
        e, layer = self.editors, self.layer
        named = [("nothing", Nothing(), layer), ("lin_a", e["lin_a"], layer), ("lin_b", e["lin_b"], layer), ("mlp", e["mlp"], layer)]
        if batch.picture.version != "clean":
            random = NormMatchedRandom(e["mlp"], picture_seed(batch.scene.scene_id, batch.picture.difficulty))
            named = named[:1] + [("oracle", Oracle(), layer)] + named[1:] + [("mlp_random", random, layer)]
        return [with_plain(batch, named)]


def sweep_name(layer: int, k: int | str, alpha: float) -> str:
    return f"sae{layer}_k{k}_a{alpha:g}"


class SweepRows:
    splits = ("validation",)

    def __init__(self, model: str):
        self.layers = common.chosen_layers(model)
        self.shared: dict[int, SharedSAE] = {}
        self.order: dict[int, list[int]] = {}
        for layer in self.layers:
            sae, saved = autoencoder.load(layer_folder(model, layer) / "sae.pt")
            self.shared[layer] = SharedSAE(sae, saved["mean"], saved["scale"])
            self.order[layer] = ranked(model, layer)

    def slots(self, layer: int, k: int | str) -> list[int]:
        """Rule 9.8: "all" switches off every clutter slot; a k above the number of candidates takes every candidate."""
        shared = self.shared[layer]
        if k == "all":
            return list(range(shared.task, shared.task + shared.clutter))
        return [shared.task + s for s in self.order[layer][:k]]

    def sweep(self) -> list[tuple[str, Editor, int]]:
        return [(sweep_name(layer, k, a), SlotEdit(self.shared[layer], self.slots(layer, k), a), layer)
                for layer in self.layers for k in PROTOCOL.sweep_k for a in PROTOCOL.sweep_alpha]

    def batches(self, batch: common.PictureBatch) -> list[Rows]:
        sweep = self.sweep()
        if batch.picture.version == "clean":
            return [with_plain(batch, [("nothing", Nothing(), self.layers[0])] + sweep)]
        first = [("nothing", Nothing(), self.layers[0])] + [(f"oracle{layer}", Oracle(), layer) for layer in self.layers]
        return [with_plain(batch, first + sweep[:3]), with_plain(batch, sweep[3:])]


ROW_SETS = {"editors": EditorRows, "sweep": SweepRows}


def share_of(a: torch.Tensor, b: torch.Tensor, size: torch.Tensor) -> float:
    """The difference between a and b as a share of the size of the notes."""
    return float((a.float() - b.float()).norm() / size.float().norm())


def main() -> None:
    parser = common.parser("answer pictures with editors at the edit layer")
    parser.add_argument("--rows", required=True, choices=list(ROW_SETS))
    args = parser.parse_args()
    ctx = common.Context.load(args.model)
    rows_of = ROW_SETS[args.rows](args.model)

    def handle(scene, offset):
        rows, engines = [], []
        saved = None
        for batch in common.picture_batches(ctx, scene, include_clean=True):
            check = offset + max(batch.picture.difficulty - 1, 0) < PROTOCOL.check_pictures
            if check and saved is None and scene_file(args.model, scene.scene_id).exists():
                with np.load(scene_file(args.model, scene.scene_id)) as z:
                    saved = {k: z[k] for k in z.files if k.startswith("h")}
            for b, (names, plans) in enumerate(rows_of.batches(batch)):
                keep = [r for r, p in enumerate(plans) if p is not None and p.editor is not None] if check else []
                inputs, positions = batch.inputs(ctx, len(plans))
                answered = engine.answer(ctx.model, ctx.processor, inputs, positions, plans, batch.gold, keep=keep)
                gaps = {}
                if "nothing" in names:
                    r = names.index("nothing")
                    gaps["nothing"] = float((answered.logits[r] - answered.logits[plans[r].source]).abs().max())
                records = common.result_rows(ctx, batch, names, answered.logprob, answered.greedy_gold, answered.texts,
                                             answered.new_tokens, gaps)
                for r, record_row in enumerate(records):
                    record_row["hook_gap"] = record_row["input_gap"] = ""
                    if r in answered.kept:
                        notes, clean, out = answered.kept[r]
                        record_row["hook_gap"] = share_of(plans[r].editor(notes, clean), out, notes)
                        key = f"h{plans[r].layer}"
                        if saved is not None and key in saved:
                            stored = torch.from_numpy(saved[key][batch.picture.difficulty]).to(notes.device)
                            record_row["input_gap"] = share_of(stored, notes, notes)
                # the plain rows of a picture are written once
                rows += records if b == 0 else [x for x in records if x["condition"] not in PLAIN]
                if check and b == 0 and batch.picture.version != "clean":
                    engines.append(common.engine_row(batch, engine.engine_gap(ctx.model, inputs, positions, plans, batch.gold, answered)))
        return {"chunk": rows, "engine": engines}

    common.run_chunks(f"eval_{args.rows}", args, common.stage_scenes(rows_of.splits), handle)


if __name__ == "__main__":
    main()
