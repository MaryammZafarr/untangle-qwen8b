"""Stage 3a: train the autoencoder grid of rule 9.6 at L1, with early stopping on validation.

The grid is shared by the workers (one per GPU; no language model is loaded), and a setting whose summary exists is
skipped, so the step resumes.
"""

import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

from untangle_qwen8b import files
from untangle_qwen8b.editors import sae as autoencoder
from untangle_qwen8b.settings import MODELS
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.fit_editors import prepare, split_ids

STAGE = "sae"


def layer_folder(model: str, layer: int) -> Path:
    return common.stage_folder(STAGE, model) / f"layer{layer}"


def fit_one(d: dict, setting: autoencoder.Setting, folder: Path, layer: int) -> dict:
    """Train one setting with early stopping, save it, and write its validation numbers."""
    began = time.time()
    sae, epochs, history = autoencoder.train(d["train"], d["by_type"], d["val"], d["mean"], d["scale"], setting)
    numbers = autoencoder.describe(sae, d["val"], d["by_type"], d["mean"], d["scale"])
    torch.save(autoencoder.state(sae, d["mean"], d["scale"], setting, epochs), folder / f"sae_{setting.name}.pt")
    summary = {"name": setting.name, "layer": layer, "setting": asdict(setting), "epochs": epochs, "history": history,
               "train_pairs": len(d["train"]), "scale": d["scale"], "quiet_limit": d["quiet_limit"], **numbers,
               "minutes": round((time.time() - began) / 60, 2)}
    if setting.partitioned:
        summary["quiet"] = numbers["clean_edit"] < d["quiet_limit"]
    files.write_json(folder / f"sae_{setting.name}.json", summary)
    return summary


def promote(folder: Path, name: str, as_name: str) -> None:
    shutil.copyfile(folder / f"sae_{name}.pt", folder / f"{as_name}.pt")


def main() -> None:
    args = common.parser("train the autoencoder grid at L1").parse_args()
    spec = MODELS[args.model]
    layer = common.chosen_layers(args.model)[0]
    folder = layer_folder(args.model, layer)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    settings = autoencoder.grid(spec.sae_task, spec.plain_sizes)
    mine = [s for i, s in enumerate(settings) if i % args.workers == args.worker and not (folder / f"sae_{s.name}.json").exists()]
    done = []
    if mine:
        d = prepare(args.model, layer, split_ids("train"), split_ids("validation"))
        for setting in mine:
            summary = fit_one(d, setting, folder, layer)
            done.append(f"{setting.name} {summary['epochs']} epochs, score {summary['val_score']:.4f}")
    print(f"fit_sae {args.model} layer {layer} worker {args.worker}: {len(done)} new ({'; '.join(done)}) "
          f"in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
