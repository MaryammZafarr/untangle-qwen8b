"""Stage 1b: the ceiling of a one-layer edit at the two chosen layers, answered, on every scene.

Rows: plain clean, plain cluttered, A and D (identity rows that must equal the plain rows exactly), then for each
chosen layer the untouched squares (`_U`) or all squares (`_all`) given their clean notes at that layer only.
The first pictures of the run also get the engine check of README note 4.
"""

import numpy as np

from untangle_qwen8b import files
from untangle_qwen8b.editors.base import CleanSwap
from untangle_qwen8b.model import engine
from untangle_qwen8b.model.hooks import RowPlan
from untangle_qwen8b.settings import PROTOCOL, TOKENS
from untangle_qwen8b.stages import common

STAGE = "ceiling"


def chosen_layers(model: str) -> tuple[int, int]:
    choice = files.read_json(common.stage_folder("layersweep", model) / "choice.json")
    return choice["L1"], choice["L2"]


def rows_for(untouched: np.ndarray, layers: tuple[int, int]) -> tuple[list[str], list[RowPlan | None]]:
    names = ["clean", "cluttered", "A", "D"]
    plans = [None, None, RowPlan(1), RowPlan(0)]
    for layer in layers:
        names += [f"cut{layer}_U", f"cut{layer}_all"]
        plans += [RowPlan(1, CleanSwap(untouched), layer), RowPlan(1, CleanSwap(np.ones(TOKENS, bool)), layer)]
    return names, plans


def max_gap(logits, row: int, reference: int) -> float:
    return float((logits[row] - logits[reference]).abs().max())


def engine_row(batch: common.PictureBatch, gap: engine.EngineGap) -> dict:
    return {"image_id": batch.picture.image_id, "max_gap": gap.max_gap, "mean_gap": gap.mean_gap,
            "greedy_gold_equal": gap.greedy_gold_equal, "answers_equal": gap.answers_equal}


def main() -> None:
    args = common.parser("answer every cluttered picture with clean notes at one chosen layer only").parse_args()
    ctx = common.Context.load(args.model)
    layers = chosen_layers(args.model)

    def handle(scene, offset):
        rows, checks = [], []
        for v, batch in enumerate(common.picture_batches(ctx, scene)):
            names, plans = rows_for(batch.masks.untouched, layers)
            inputs, positions = batch.inputs(ctx, len(plans))
            answered = engine.answer(ctx.model, ctx.processor, inputs, positions, plans, batch.gold)
            gaps = {"A": max_gap(answered.logits, 2, 1), "D": max_gap(answered.logits, 3, 0)}
            rows += common.result_rows(ctx, batch, names, answered.logprob, answered.greedy_gold, answered.texts,
                                       answered.new_tokens, gaps)
            if offset + v < PROTOCOL.check_pictures:
                checks.append(engine_row(batch, engine.engine_gap(ctx.model, inputs, positions, plans, batch.gold, answered)))
        return {"chunk": rows, "engine": checks}

    common.run_chunks(STAGE, args, common.stage_scenes(), handle)


if __name__ == "__main__":
    main()
