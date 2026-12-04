"""Stage 3c: attribution of every clutter slot on the validation pictures, or (--ablate) direct ablation of the top 16.

Attribution (rule 9.7) gives each slot its first-order gain in log p from being switched off, one picture per pass.
Direct ablation switches each of the top-ranked slots off on its own and scores the picture (log p only); it is
reported beside the ranking and does not change it.
"""

from untangle_qwen8b.editors import sae as autoencoder
from untangle_qwen8b.editors.sae import SharedSAE, SlotEdit
from untangle_qwen8b.model import engine
from untangle_qwen8b.model.attribution import attribution, gradients, slot_gains
from untangle_qwen8b.model.hooks import RowPlan
from untangle_qwen8b.settings import PROTOCOL
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.fit_sae import layer_folder
from untangle_qwen8b.stages.ranking import ranked


def load_shared(model: str) -> dict[int, SharedSAE]:
    out = {}
    for layer in common.chosen_layers(model):
        sae, saved = autoencoder.load(layer_folder(model, layer) / "sae.pt")
        out[layer] = SharedSAE(sae, saved["mean"], saved["scale"])
    return out


def folds_main(args) -> None:
    """Stage 4: attribution of every fold's autoencoder at the frozen layer; one gradient per picture serves all."""
    from untangle_qwen8b.stages.crossfit import fold_folder, frozen

    fr = frozen(args.model)
    scenes = common.stage_scenes(["validation"])
    if fr["k"] == "all":
        # every clutter slot is switched off, so no ranking is needed
        common.run_chunks("attrib_test", args, scenes, lambda scene, offset: {"chunk": []})
        return
    ctx = common.Context.load(args.model)
    layer = fr["layer"]
    shared = {}
    for fold in range(PROTOCOL.folds):
        sae, saved = autoencoder.load(fold_folder(args.model, fold) / "sae.pt")
        shared[fold] = SharedSAE(sae, saved["mean"], saved["scale"])

    def attribute(scene, offset):
        rows = []
        for batch in common.picture_batches(ctx, scene):
            inputs, positions = batch.inputs(ctx, 1, clean_first=False)
            g, h, logp, finite = gradients(ctx.model, inputs, positions, batch.gold, [layer])
            for fold, sae in shared.items():
                rows.append({"image_id": batch.picture.image_id, "scene_id": scene.scene_id, "version": batch.picture.version,
                             "fold": fold, "logprob": logp, "finite": finite,
                             "gains": " ".join(f"{v:.6g}" for v in slot_gains(sae, h[layer], g[layer]).tolist())})
        return {"chunk": rows}

    common.run_chunks("attrib_test", args, scenes, attribute)


def main() -> None:
    parser = common.parser("attribution of the clutter slots, or direct ablation of the top ones")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--folds", action="store_true", help="stage 4: every fold's autoencoder at the frozen layer")
    args = parser.parse_args()
    if args.folds:
        folds_main(args)
        return
    ctx = common.Context.load(args.model)
    shared = load_shared(args.model)
    tops = {layer: ranked(args.model, layer)[:PROTOCOL.rank_check] for layer in shared} if args.ablate else {}

    def attribute(scene, offset):
        rows = []
        for batch in common.picture_batches(ctx, scene):
            inputs, positions = batch.inputs(ctx, 1, clean_first=False)
            gains, logp, finite = attribution(ctx.model, inputs, positions, batch.gold, shared)
            for layer, g in gains.items():
                rows.append({"image_id": batch.picture.image_id, "scene_id": scene.scene_id, "version": batch.picture.version,
                             "layer": layer, "logprob": logp, "finite": finite, "gains": " ".join(f"{v:.6g}" for v in g.tolist())})
        return {"chunk": rows}

    def ablate(scene, offset):
        rows = []
        edits = [(layer, slot, r + 1) for layer, slots in tops.items() for r, slot in enumerate(slots)]
        for batch in common.picture_batches(ctx, scene):
            plans = [None] + [RowPlan(0, SlotEdit(shared[layer], [shared[layer].task + slot], 0.0), layer) for layer, slot, _ in edits]
            inputs, positions = batch.inputs(ctx, len(plans), clean_first=False)
            scored = engine.score_only(ctx.model, inputs, positions, plans, batch.gold)
            for e, (layer, slot, r) in enumerate(edits):
                rows.append({"image_id": batch.picture.image_id, "scene_id": scene.scene_id, "version": batch.picture.version,
                             "layer": layer, "slot": slot, "rank": r, "logprob": scored.logprob[e + 1],
                             "logprob_gain": scored.logprob[e + 1] - scored.logprob[0]})
        return {"chunk": rows}

    common.run_chunks("ablate" if args.ablate else "attrib", args, common.stage_scenes(["validation"]),
                      ablate if args.ablate else attribute)


if __name__ == "__main__":
    main()
