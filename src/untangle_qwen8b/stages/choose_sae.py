"""Stage 3b: choose the autoencoders on validation (rule 9.4), train the chosen one at L2, and find candidate slots.

Partitioned: the lowest validation leak loss among the quiet settings, or the quietest if none is quiet (said so).
Plain: the lowest validation rebuild error. Candidate clutter slots fire more on cluttered than on clean validation
tokens (rule 9.7). The plain SAE's features are ranked by mean activation on cluttered tokens minus their clean twins,
on the training scenes (rule 9.9).
"""

import time

import torch

from untangle_qwen8b import files
from untangle_qwen8b.editors import sae as autoencoder
from untangle_qwen8b.settings import MODELS
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.fit_editors import prepare, split_ids
from untangle_qwen8b.stages.fit_sae import STAGE, fit_one, layer_folder, promote


def activity(folder, d: dict) -> int:
    """Write how strongly every clutter slot fires on cluttered and on clean validation tokens; count the candidates."""
    sae, saved = autoencoder.load(folder / "sae.pt")
    sae.to(d["train"].h.device)
    means = autoencoder.slot_means(sae, d["val"], saved["mean"].to(d["train"].h.device), saved["scale"])
    rows = [{"slot": i, "cluttered_mean": float(means["cluttered"][sae.task + i]), "clean_mean": float(means["clean"][sae.task + i]),
             "candidate": bool(means["cluttered"][sae.task + i] > means["clean"][sae.task + i])} for i in range(sae.clutter)]
    files.write_csv(folder / "activity.csv", rows)
    return sum(r["candidate"] for r in rows)


def main() -> None:
    args = common.parser("choose the autoencoders and train the chosen one at the second layer").parse_args()
    started = time.time()
    spec = MODELS[args.model]
    first, second = common.chosen_layers(args.model)
    folder = layer_folder(args.model, first)
    fits = [files.read_json(folder / f"sae_{s.name}.json") for s in autoencoder.grid(spec.sae_task, spec.plain_sizes)]
    parts = [f for f in fits if f["setting"]["clutter"]]
    plains = [f for f in fits if not f["setting"]["clutter"]]
    quiet = [f for f in parts if f["quiet"]]
    part = min(quiet, key=lambda f: f["val_leak_loss"]) if quiet else min(parts, key=lambda f: f["clean_edit"])
    plain = min(plains, key=lambda f: f["val_score"])
    promote(folder, part["name"], "sae")
    promote(folder, plain["name"], "plain")

    d = prepare(args.model, first, split_ids("train"), split_ids("validation"))
    candidates = {first: activity(folder, d)}
    plain_sae, saved = autoencoder.load(folder / "plain.pt")
    gap = autoencoder.twin_gap(plain_sae.to(d["train"].h.device), d["train"], saved["mean"].to(d["train"].h.device), saved["scale"])
    order = torch.argsort(gap, descending=True).tolist()
    files.write_csv(folder / "plain_rank.csv", [{"rank": r + 1, "slot": s, "cluttered_minus_clean": float(gap[s])} for r, s in enumerate(order)])
    del d, plain_sae
    torch.cuda.empty_cache()

    second_folder = layer_folder(args.model, second)
    second_folder.mkdir(parents=True, exist_ok=True)
    d = prepare(args.model, second, split_ids("train"), split_ids("validation"))
    again = fit_one(d, autoencoder.Setting(**part["setting"]), second_folder, second)
    promote(second_folder, part["name"], "sae")
    candidates[second] = activity(second_folder, d)
    files.write_json(common.stage_folder(STAGE, args.model) / "choice.json", {
        "partitioned": part["name"], "partitioned_quiet": part["quiet"], "plain": plain["name"],
        "candidates": {str(k): v for k, v in candidates.items()}, "epochs": {str(first): part["epochs"], str(second): again["epochs"]},
        "plain_epochs": plain["epochs"], "minutes": round((time.time() - started) / 60, 2)})
    print(f"choose_sae {args.model}: partitioned {part['name']} ({'quiet' if part['quiet'] else 'not quiet'}), plain {plain['name']}, "
          f"candidates {candidates}")


if __name__ == "__main__":
    main()
