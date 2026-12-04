"""Stage 3d: join the attributions into one ranking of the candidate clutter slots per layer (rule 9.7).

Candidates (slots that fire more on cluttered than on clean validation tokens) are ordered by their mean
attribution gain over the validation pictures, largest gain first.
"""

import numpy as np
import pandas as pd

from untangle_qwen8b import files
from untangle_qwen8b.stages import common
from untangle_qwen8b.stages.fit_sae import STAGE, layer_folder


def ranked(model: str, layer: int) -> list[int]:
    """The ranked candidate clutter slots of one layer (indices within the clutter block), best first."""
    table = files.read_csv(layer_folder(model, layer) / "rank.csv")
    return [int(r["slot"]) for r in sorted((r for r in table if r["rank"] != ""), key=lambda r: int(r["rank"]))]


def main() -> None:
    args = common.parser("rank the candidate clutter slots").parse_args()
    table = pd.concat([pd.DataFrame(files.read_csv(f)) for f in sorted(common.stage_folder("attrib", args.model).glob("chunk_*.csv"))])
    counts = {}
    for layer in common.chosen_layers(args.model):
        rows = table[table["layer"].astype(int) == layer]
        gain = np.mean([np.array(g.split(), dtype=float) for g in rows["gains"]], axis=0)
        activity = files.read_csv(layer_folder(args.model, layer) / "activity.csv")
        candidates = sorted((int(a["slot"]) for a in activity if a["candidate"] == "True"), key=lambda s: -gain[s])
        rank = {s: r + 1 for r, s in enumerate(candidates)}
        out = [{"rank": rank.get(int(a["slot"]), ""), "slot": int(a["slot"]), "candidate": a["candidate"], "gain": float(gain[int(a["slot"])]),
                "cluttered_mean": a["cluttered_mean"], "clean_mean": a["clean_mean"]} for a in activity]
        out.sort(key=lambda r: r["rank"] if r["rank"] != "" else len(out) + 1)
        files.write_csv(layer_folder(args.model, layer) / "rank.csv", out)
        counts[str(layer)] = len(candidates)
    files.write_json(common.stage_folder(STAGE, args.model) / "ranked.json", {"pictures": table["image_id"].nunique(), "candidates": counts})
    print(f"ranking {args.model}: {table['image_id'].nunique()} pictures, candidates per layer {counts}")


if __name__ == "__main__":
    main()
