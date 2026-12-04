"""Answer pictures with editors put into the model at the edit layer, for one named set of rows.

Row sets:
  editors  stage 2 on validation: nothing, oracle, lin_a, lin_b, mlp and the MLP-sized random edit
           (the cluttered batch has 8 rows, like the ceiling, so the oracle row can be compared with it exactly)
Every set gives clean pictures their own batch, edited from row 0, so "clean pictures do not get worse" can be read.
On the first pictures of the run each edit row is also checked: the edit made inside the model must equal the editor
run again on the same notes (exact), and the gap to the saved activations is reported.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from untangle_qwen8b.editors import store
from untangle_qwen8b.editors.base import Editor, NormMatchedRandom, Nothing, Oracle, picture_seed
from untangle_qwen8b.model import engine
from untangle_qwen8b.model.hooks import RowPlan
from untangle_qwen8b.settings import PROTOCOL
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.acts import scene_file

Rows = tuple[list[str], list[RowPlan | None]]


@dataclass
class RowSet:
    splits: tuple[str, ...]
    make: Callable[["Bank", common.PictureBatch], Rows]


class Bank:
    """The fitted editors a row set needs, loaded once per worker."""

    def __init__(self, model: str, layer: int, families: tuple[str, ...]):
        self.layer = layer
        folder = common.stage_folder("editors", model) / f"layer{layer}"
        self.editors: dict[str, Editor] = {f: store.load(folder / f"{f}.pt") for f in families}

    def __getitem__(self, name: str) -> Editor:
        return self.editors[name]


def edited(names_and_editors: list[tuple[str, Editor]], source: int, layer: int) -> Rows:
    return [n for n, _ in names_and_editors], [RowPlan(source, e, layer) for _, e in names_and_editors]


def editors_rows(bank: Bank, batch: common.PictureBatch) -> Rows:
    layer = bank.layer
    if batch.picture.version == "clean":
        names, plans = edited([("nothing", Nothing()), ("lin_a", bank["lin_a"]), ("lin_b", bank["lin_b"]), ("mlp", bank["mlp"])], 0, layer)
        return ["clean"] + names, [None] + plans
    random = NormMatchedRandom(bank["mlp"], picture_seed(batch.scene.scene_id, batch.picture.difficulty))
    names, plans = edited([("nothing", Nothing()), ("oracle", Oracle()), ("lin_a", bank["lin_a"]), ("lin_b", bank["lin_b"]),
                           ("mlp", bank["mlp"]), ("mlp_random", random)], 1, layer)
    return ["clean", "cluttered"] + names, [None, None] + plans


ROW_SETS: dict[str, RowSet] = {
    "editors": RowSet(("validation",), editors_rows),
}
FAMILIES = {"editors": ("lin_a", "lin_b", "mlp")}


def share_of(a: torch.Tensor, b: torch.Tensor, size: torch.Tensor) -> float:
    """The difference between a and b as a share of the size of the notes."""
    return float((a.float() - b.float()).norm() / size.float().norm())


def main() -> None:
    parser = common.parser("answer pictures with editors at the edit layer")
    parser.add_argument("--rows", required=True, choices=list(ROW_SETS))
    args = parser.parse_args()
    ctx = common.Context.load(args.model)
    row_set = ROW_SETS[args.rows]
    bank = Bank(args.model, common.chosen_layers(args.model)[0], FAMILIES[args.rows])

    def handle(scene, offset):
        rows, engines = [], []
        saved = None
        for batch in common.picture_batches(ctx, scene, include_clean=True):
            names, plans = row_set.make(bank, batch)
            cluttered_index = batch.picture.difficulty - 1
            check = offset + max(cluttered_index, 0) < PROTOCOL.check_pictures
            keep = [r for r, p in enumerate(plans) if p is not None and p.editor is not None] if check else []
            inputs, positions = batch.inputs(ctx, len(plans))
            answered = engine.answer(ctx.model, ctx.processor, inputs, positions, plans, batch.gold, keep=keep)
            nothing = names.index("nothing")
            gaps = {"nothing": float((answered.logits[nothing] - answered.logits[plans[nothing].source]).abs().max())}
            records = common.result_rows(ctx, batch, names, answered.logprob, answered.greedy_gold, answered.texts,
                                         answered.new_tokens, gaps)
            if check and saved is None and scene_file(args.model, scene.scene_id).exists():
                with np.load(scene_file(args.model, scene.scene_id)) as z:
                    saved = {k: z[k] for k in z.files if k.startswith("h")}
            for r, record_row in enumerate(records):
                record_row["hook_gap"] = record_row["input_gap"] = ""
                if r in answered.kept:
                    notes, clean, out = answered.kept[r]
                    record_row["hook_gap"] = share_of(plans[r].editor(notes, clean), out, notes)
                    key = f"h{plans[r].layer}"
                    if saved is not None and key in saved:
                        stored = torch.from_numpy(saved[key][batch.picture.difficulty]).to(notes.device)
                        record_row["input_gap"] = share_of(stored, notes, notes)
            rows += records
            if check and batch.picture.version != "clean":
                engines.append(common.engine_row(batch, engine.engine_gap(ctx.model, inputs, positions, plans, batch.gold, answered)))
        return {"chunk": rows, "engine": engines}

    common.run_chunks(f"eval_{args.rows}", args, common.stage_scenes(row_set.splits), handle)


if __name__ == "__main__":
    main()
