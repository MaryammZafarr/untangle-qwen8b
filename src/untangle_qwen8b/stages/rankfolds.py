"""Stage 4b: rank each fold's candidate clutter slots (rule 9.7) and compute the mechanism features (RULES section 8).

The ranking joins the per-fold attributions of the validation pictures (only needed when the frozen k is a number).
The mechanism features use the saved activations of each fold's test scenes and its frozen edit, offline:
  - leak left: mean 1 - cos(h', h_c) against 1 - cos(h, h_c), per square type;
  - probe 2 inputs: per cluttered picture, the mean of h' - h_c and of h - h_c over its untouched squares;
  - clutter-block activity on the clean pictures' tokens.
"""

import numpy as np
import pandas as pd
import torch

from untangle_qwen8b import files, paths
from untangle_qwen8b.data.squares import CLUTTER, TYPE_NAMES
from untangle_qwen8b.editors import sae as autoencoder
from untangle_qwen8b.editors.pairs import load_scenes
from untangle_qwen8b.editors.sae import SharedSAE
from untangle_qwen8b.settings import OBJECTS, PROTOCOL
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.crossfit import STAGE, fold_folder, fold_of, fold_scenes, frozen
from untangle_qwen8b.stages.evaluate import TestEdits


def rank_fold(model: str, fold: int, gains: np.ndarray | None) -> int:
    folder = fold_folder(model, fold)
    activity = files.read_csv(folder / "activity.csv")
    score = gains if gains is not None else np.zeros(len(activity))
    candidates = sorted((int(a["slot"]) for a in activity if a["candidate"] == "True"), key=lambda s: -score[s])
    rank = {s: r + 1 for r, s in enumerate(candidates)}
    rows = [{"rank": rank.get(int(a["slot"]), ""), "slot": int(a["slot"]), "candidate": a["candidate"], "gain": float(score[int(a["slot"])]),
             "cluttered_mean": a["cluttered_mean"], "clean_mean": a["clean_mean"]} for a in activity]
    rows.sort(key=lambda r: r["rank"] if r["rank"] != "" else len(rows) + 1)
    files.write_csv(folder / "rank.csv", rows)
    return len(candidates)


def mechanism(model: str, fold: int, test_ids: list[int], layer: int, edits: "TestEdits") -> None:
    arrays = load_scenes(paths.ACTS / model / OBJECTS.name, layer, test_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h = torch.from_numpy(arrays["h"]).to(device).float()
    types = torch.from_numpy(arrays["types"].astype(np.int64)).to(device)
    edit = edits.sae(fold)
    shared = edits.shared[fold]
    sums = {(t, when): [0.0, 0] for t in range(len(TYPE_NAMES)) for when in ("before", "after")}
    pictures = {"scene_id": [], "version": [], "before": [], "after": []}
    clean_l1, clean_active, clean_tokens = 0.0, 0.0, 0
    with torch.no_grad():
        for i, scene_id in enumerate(arrays["scene_id"]):
            clean = h[i, 0]
            code = shared.code(clean)[:, shared.task:]
            clean_l1 += float(code.sum())
            clean_active += float((code > 0).any(1).sum())
            clean_tokens += len(clean)
            for v in range(1, h.shape[1]):
                before = h[i, v]
                after = before - edit.delta(before)
                for when, notes in (("before", before), ("after", after)):
                    leak = 1 - torch.nn.functional.cosine_similarity(notes, clean, dim=-1)
                    for t in range(len(TYPE_NAMES)):
                        pick = types[i, v] == t
                        sums[(t, when)][0] += float(leak[pick].sum())
                        sums[(t, when)][1] += int(pick.sum())
                untouched = types[i, v] != CLUTTER
                pictures["scene_id"].append(int(scene_id))
                pictures["version"].append(OBJECTS.versions[v])
                pictures["before"].append((before - clean)[untouched].mean(0).half().cpu().numpy())
                pictures["after"].append((after - clean)[untouched].mean(0).half().cpu().numpy())
    out = fold_folder(model, fold)
    files.write_npz(out / "mechanism.npz", {"scene_id": np.array(pictures["scene_id"]), "version": np.array(pictures["version"]),
                                             "before": np.stack(pictures["before"]), "after": np.stack(pictures["after"])})
    files.write_csv(out / "leak_left.csv", [{"type": TYPE_NAMES[t], "when": when, "tokens": n, "mean_one_minus_cos": total / n if n else float("nan")}
                                            for (t, when), (total, n) in sorted(sums.items())])
    files.write_json(out / "clutter_on_clean.json", {"mean_l1": clean_l1 / clean_tokens, "share_active": clean_active / clean_tokens})


def main() -> None:
    args = common.parser("rank each fold's clutter slots and compute the mechanism features").parse_args()
    fr = frozen(args.model)
    folds = fold_of()
    attrib = common.stage_folder("attrib_test", args.model)
    table = pd.concat([pd.DataFrame(files.read_csv(f)) for f in sorted(attrib.glob("chunk_*.csv")) if f.stat().st_size > 0]) \
        if fr["k"] != "all" else None
    counts = {}
    for fold in range(PROTOCOL.folds):
        gains = None
        if table is not None:
            rows = table[table["fold"].astype(int) == fold]
            gains = np.mean([np.array(g.split(), dtype=float) for g in rows["gains"]], axis=0)
        counts[str(fold)] = rank_fold(args.model, fold, gains)
    edits = TestEdits(args.model)
    for fold in range(PROTOCOL.folds):
        mechanism(args.model, fold, fold_scenes(folds, fold)[1], fr["layer"], edits)
    files.write_json(common.stage_folder(STAGE, args.model) / "ranked.json", {"candidates": counts, "k": fr["k"]})
    print(f"rankfolds {args.model}: candidates per fold {counts}")


if __name__ == "__main__":
    main()
