"""Stage 4a: fit every editor of the test on each cross-fit fold, with the settings frozen after stage 3.

RULES section 2: each fold's editors are trained on the other folds' scenes (340 of the 425 outside validation) and
edit only their own 85. Validation scenes are never trained on here (they only pick candidate slots, as in stage 3)
and never tested. The normalisation and type weights are fitted again on each training set (rule 9.3), and every
editor trains for the frozen number of epochs (rule 9.10), so validation is not used for stopping.
"""

import os
import time
from pathlib import Path

import torch

from untangle_qwen8b import files, paths
from untangle_qwen8b.data import dataset
from untangle_qwen8b.data.folds import VALIDATION, make_folds
from untangle_qwen8b.editors import sae as autoencoder
from untangle_qwen8b.editors import store
from untangle_qwen8b.editors.linear import fit_ablate, fit_ridge
from untangle_qwen8b.editors.mlp import fit_mlp
from untangle_qwen8b.editors.pairs import leak_loss
from untangle_qwen8b.editors.sae import SharedSAE, SlotEdit, clutter_slots
from untangle_qwen8b.settings import OBJECTS, PROTOCOL
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.choose_sae import activity
from untangle_qwen8b.stages.fit_editors import prepare

STAGE = "test"


def frozen_path(model: str) -> Path:
    return Path(os.environ.get("UQ8_FROZEN", str(paths.ROOT / "frozen" / f"{model}_{OBJECTS.name}.json")))


def frozen(model: str) -> dict:
    """The settings frozen after stage 3 and committed before the test."""
    path = frozen_path(model)
    assert path.exists(), f"no frozen settings at {path}: freeze stage 3's choice and commit it before the test"
    return files.read_json(path)


def fold_of() -> dict[int, int | str]:
    scenes = dataset.load_scenes(OBJECTS, limit=common.scene_limit())
    return make_folds((s.scene_id, s.split) for s in scenes)


def fold_scenes(folds: dict[int, int | str], fold: int) -> tuple[list[int], list[int], list[int]]:
    """Training, test and validation scenes of one fold; split hygiene is asserted here."""
    train = sorted(s for s, f in folds.items() if f not in (VALIDATION, fold))
    test = sorted(s for s, f in folds.items() if f == fold)
    val = sorted(s for s, f in folds.items() if f == VALIDATION)
    assert not set(train) & set(test), "a fold's editor must never be trained on a scene it edits"
    assert not set(val) & (set(train) | set(test)), "validation scenes are never trained on or tested"
    return train, test, val


def fold_folder(model: str, fold: int) -> Path:
    return common.stage_folder(STAGE, model) / f"fold{fold}"


def parse(setting: str) -> dict[str, float]:
    """'rank=16 strength=0.1' -> {'rank': 16, 'strength': 0.1}"""
    return {k: float(v) for k, v in (part.split("=") for part in setting.split())}


def fit_fold(model: str, fold: int, fr: dict, folds: dict) -> dict:
    began = time.time()
    train_ids, test_ids, val_ids = fold_scenes(folds, fold)
    layer = fr["layer"]
    d = prepare(model, layer, train_ids, val_ids)
    out = fold_folder(model, fold)
    out.mkdir(parents=True, exist_ok=True)
    partitioned = autoencoder.Setting(**fr["partitioned"]["setting"])
    sae, _, _ = autoencoder.train(d["train"], d["by_type"], None, d["mean"], d["scale"], partitioned, epochs=fr["partitioned"]["epochs"])
    torch.save(autoencoder.state(sae, d["mean"], d["scale"], partitioned, fr["partitioned"]["epochs"]), out / "sae.pt")
    plain_setting = autoencoder.Setting(**fr["plain"]["setting"])
    plain, _, _ = autoencoder.train(d["train"], d["by_type"], None, d["mean"], d["scale"], plain_setting, epochs=fr["plain"]["epochs"])
    torch.save(autoencoder.state(plain, d["mean"], d["scale"], plain_setting, fr["plain"]["epochs"]), out / "plain.pt")
    gap = autoencoder.twin_gap(plain, d["train"], d["mean"], d["scale"])
    order = torch.argsort(gap, descending=True).tolist()
    files.write_csv(out / "plain_rank.csv", [{"rank": r + 1, "slot": s, "cluttered_minus_clean": float(gap[s])} for r, s in enumerate(order)])
    k = int(parse(fr["lin_a"])["k"])
    store.save(dict(fit_ablate(d["train"], d["by_type"], ks=(k,)))[f"k={k}"], out / "lin_a.pt", setting=fr["lin_a"])
    ridge = parse(fr["lin_b"])
    (_, lin_b), = fit_ridge(d["train"], d["by_type"], d["mean"], d["scale"], ranks=(int(ridge["rank"]),), strengths=(ridge["strength"],))
    store.save(lin_b, out / "lin_b.pt", setting=fr["lin_b"])
    mlp, _, _ = fit_mlp(d["train"], d["by_type"], None, None, d["mean"], d["scale"], epochs=fr["mlp_epochs"])
    store.save(mlp, out / "mlp.pt", setting=f"epochs={fr['mlp_epochs']}")
    candidates = activity(out, d)
    loss, clean_edit = leak_loss(SlotEdit(SharedSAE(sae, d["mean"], d["scale"]), clutter_slots(sae), 0.0).delta, d["val"], d["by_type"], d["scale"])
    summary = {"fold": fold, "layer": layer, "train_scenes": train_ids, "test_scenes": test_ids, "val_scenes": val_ids,
               "train_pairs": len(d["train"]), "scale": d["scale"], "candidates": candidates, "quiet_limit": d["quiet_limit"],
               "full_clutter_edit": {"val_leak_loss": loss, "clean_edit": clean_edit, "quiet": clean_edit < d["quiet_limit"]},
               "minutes": round((time.time() - began) / 60, 2)}
    files.write_json(out / "summary.json", summary)
    return summary


def main() -> None:
    args = common.parser("fit every editor of the test on each cross-fit fold").parse_args()
    fr = frozen(args.model)
    folds = fold_of()
    started = time.time()
    done = []
    for fold in range(PROTOCOL.folds):
        if fold % args.workers != args.worker or (fold_folder(args.model, fold) / "summary.json").exists():
            continue
        summary = fit_fold(args.model, fold, fr, folds)
        done.append(f"fold {fold}: {len(summary['train_scenes'])} training scenes, {summary['candidates']} candidates")
    print(f"crossfit {args.model} worker {args.worker}: {'; '.join(done) or 'nothing new'} in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
