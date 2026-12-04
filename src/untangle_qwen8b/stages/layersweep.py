"""Stage 1a: clean notes at one decoder layer only, scored without answering, on the validation scenes.

For every sweep layer L, two rows: all 256 image tokens get their clean notes at L (`cutL_all`, which ranks the layers,
README note 2) and only the untouched squares do (`cutL_U`, reported beside it).
"""

import numpy as np

from untangle_qwen8b.editors.base import CleanSwap
from untangle_qwen8b.model import engine
from untangle_qwen8b.model.hooks import RowPlan
from untangle_qwen8b.settings import PROTOCOL, TOKENS
from untangle_qwen8b.stages import common

STAGE = "layersweep"


def rows_for(untouched: np.ndarray, layers=PROTOCOL.sweep_layers) -> tuple[list[str], list[RowPlan | None]]:
    names, plans = ["clean", "cluttered"], [None, None]
    for layer in layers:
        names += [f"cut{layer}_all", f"cut{layer}_U"]
        plans += [RowPlan(1, CleanSwap(np.ones(TOKENS, bool)), layer), RowPlan(1, CleanSwap(untouched), layer)]
    return names, plans


def main() -> None:
    args = common.parser("clean notes at one layer only, log p of the correct answer, validation scenes").parse_args()
    ctx = common.Context.load(args.model)

    def handle(scene, offset):
        rows = []
        for batch in common.picture_batches(ctx, scene):
            names, plans = rows_for(batch.masks.untouched)
            inputs, positions = batch.inputs(ctx, len(plans))
            scored = engine.score_only(ctx.model, inputs, positions, plans, batch.gold)
            rows += common.result_rows(ctx, batch, names, scored.logprob, scored.greedy_gold)
        return {"chunk": rows}

    common.run_chunks(STAGE, args, common.stage_scenes(["validation"]), handle)


if __name__ == "__main__":
    main()
