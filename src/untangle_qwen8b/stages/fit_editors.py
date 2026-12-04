"""Stage 2b: fit the cheap editors at L1 on the training scenes and choose their settings on validation (rule 9.4).

Each family keeps the setting with the lowest validation leak loss among the quiet ones (mean edit on clean tokens
below 5% of the background leak); if none is quiet, the quietest, and the summary says so.
"""

import time

import torch

from untangle_qwen8b import files, paths
from untangle_qwen8b.editors import store
from untangle_qwen8b.editors.linear import fit_ablate, fit_ridge
from untangle_qwen8b.editors.mlp import fit_mlp
from untangle_qwen8b.editors.pairs import Pairs, leak_loss, leak_table, load_scenes, normaliser, quiet_reference, type_weights
from untangle_qwen8b.settings import OBJECTS, PROTOCOL
from untangle_qwen8b.stages import common

STAGE = "editors"
FAMILIES = ("lin_a", "lin_b", "mlp")


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_ids(split: str) -> list[int]:
    return [s.scene_id for s in common.stage_scenes([split])]


def prepare(model: str, layer: int, train_ids, val_ids) -> dict:
    """Training and validation pairs with their type weights, normalisation and quiet limit."""
    folder = paths.ACTS / model / OBJECTS.name
    train = Pairs.from_arrays(load_scenes(folder, layer, train_ids), device())
    val = Pairs.from_arrays(load_scenes(folder, layer, val_ids), device()) if val_ids else None
    by_type = type_weights(train)
    mean, scale = normaliser(train)
    return {"train": train, "val": val, "by_type": by_type, "mean": mean, "scale": scale,
            "quiet_limit": PROTOCOL.quiet * quiet_reference(val) if val is not None else None}


def choose(rows: list[dict]) -> dict:
    """Rule 9.4 within one family."""
    quiet = [r for r in rows if r["quiet"]]
    return min(quiet, key=lambda r: r["val_leak_loss"]) if quiet else min(rows, key=lambda r: r["clean_edit"])


def main() -> None:
    args = common.parser("fit the cheap editors and choose their settings on validation").parse_args()
    started = time.time()
    layer = common.chosen_layers(args.model)[0]
    d = prepare(args.model, layer, split_ids("train"), split_ids("validation"))
    out = common.stage_folder(STAGE, args.model)
    files.write_csv(out / f"layer{layer}" / "leak.csv",
                    [{**r, "scenes": "train"} for r in leak_table(d["train"], list(OBJECTS.versions))]
                    + [{**r, "scenes": "validation"} for r in leak_table(d["val"], list(OBJECTS.versions))])
    candidates = [("lin_a", s, e) for s, e in fit_ablate(d["train"], d["by_type"])]
    candidates += [("lin_b", s, e) for s, e in fit_ridge(d["train"], d["by_type"], d["mean"], d["scale"])]
    mlp, epochs, history = fit_mlp(d["train"], d["by_type"], d["val"], d["by_type"], d["mean"], d["scale"])
    candidates.append(("mlp", f"epochs={epochs}", mlp))
    rows = []
    for family, setting, editor in candidates:
        loss, clean_edit = leak_loss(editor.delta, d["val"], d["by_type"], d["scale"])
        rows.append({"family": family, "setting": setting, "val_leak_loss": loss, "clean_edit": clean_edit,
                     "quiet_limit": d["quiet_limit"], "quiet": clean_edit < d["quiet_limit"], "chosen": False, "editor": editor})
    chosen = {}
    for family in FAMILIES:
        best = choose([r for r in rows if r["family"] == family])
        best["chosen"] = True
        store.save(best["editor"], out / f"layer{layer}" / f"{family}.pt", setting=best["setting"])
        chosen[family] = {k: best[k] for k in ["setting", "val_leak_loss", "clean_edit", "quiet"]}
    files.write_csv(out / f"layer{layer}" / "fit.csv", [{k: v for k, v in r.items() if k != "editor"} for r in rows])
    files.write_json(out / "summary.json", {
        "layer": layer, "train_scenes": len(d["train"].scene_ids), "val_scenes": len(d["val"].scene_ids), "train_pairs": len(d["train"]),
        "type_weights": dict(zip(["object", "background", "clutter"], d["by_type"].tolist())), "scale": d["scale"],
        "quiet_limit": d["quiet_limit"], "mlp_epochs": epochs, "mlp_val_history": history, "chosen": chosen,
        "minutes": round((time.time() - started) / 60, 2),
    })
    print(f"fit {args.model} layer {layer}: " + ", ".join(f"{f} {c['setting']}" for f, c in chosen.items())
          + f" in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
