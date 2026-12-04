"""The layer rule of README note 2, applied to the stage 1a sweep on the validation scenes.

share(L) = sum(log p of cutL_all - log p of A) / sum(log p of the clean picture - log p of A), pooled over the
cluttered validation pictures, with a 95% range from scene resamples.
L1 is the deepest sweep layer whose range starts at or above the floor (0.90); L2 the next sweep layer deeper
(the next shallower if L1 is the deepest). If no layer qualifies, L1 is the layer with the largest share.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import Estimate, SceneSums, load_rows
from untangle_qwen8b.settings import MODELS, OBJECTS, PROTOCOL

SWEEP_ROW = re.compile(r"^cut(\d+)_(all|U)$")


def shares(table: pd.DataFrame) -> dict[str, dict[int, Estimate]]:
    """Share of the clean gap in log p won back by each sweep row, for `all` and `U`."""
    lp = table.pivot_table(index=["scene_id", "image_id"], columns="condition", values="logprob", aggfunc="first").reset_index()
    sums = SceneSums(lp["scene_id"].to_numpy())
    gap = lp["clean"] - lp["cluttered"]
    out: dict[str, dict[int, Estimate]] = {"all": {}, "U": {}}
    for name in lp.columns:
        found = SWEEP_ROW.match(str(name))
        if found:
            out[found.group(2)][int(found.group(1))] = sums.ratio(lp[name] - lp["cluttered"], gap)
    return out


def choose(share_all: dict[int, Estimate], floor: float = PROTOCOL.layer_share_floor) -> dict:
    layers = sorted(share_all)
    qualified = [layer for layer in layers if share_all[layer].low >= floor]
    first = max(qualified) if qualified else max(layers, key=lambda layer: share_all[layer].value)
    deeper = [layer for layer in layers if layer > first]
    second = min(deeper) if deeper else max(layer for layer in layers if layer < first)
    return {"L1": first, "L2": second, "qualified": bool(qualified), "qualifying_layers": qualified, "floor": floor}


def report(table: pd.DataFrame, found: dict[str, dict[int, Estimate]], choice: dict, model: str) -> list[str]:
    pictures = table["image_id"].nunique()
    scenes = table["scene_id"].nunique()
    lines = [f"# Layer sweep (stage 1a): {model} on {OBJECTS.name}", "",
             f"{pictures} cluttered validation pictures from {scenes} scenes, scored without answering. Each row gives clean "
             "notes at one decoder layer only: `cutL_all` to all 256 image tokens (ranks the layers), `cutL_U` to the "
             "untouched squares (reported). Share = (row − A) / (clean − A) in log p of the correct answer; 95% ranges "
             f"from {PROTOCOL.boot:,} scene resamples.", "",
             "## Choice (README note 2, fixed before any data)", ""]
    if choice["qualified"]:
        lines.append(f"Deepest layer whose `cutL_all` range starts at or above {choice['floor']:.2f}: **L1 = {choice['L1']}**; "
                     f"next sweep layer deeper: **L2 = {choice['L2']}**. Qualifying layers: {choice['qualifying_layers']}.")
    else:
        lines.append(f"No layer's range starts at or above {choice['floor']:.2f}, so L1 is the largest share: "
                     f"**L1 = {choice['L1']}**, **L2 = {choice['L2']}**.")
    lines += ["", "| layer | share, all squares % | share, untouched squares % |", "|---|---|---|"]
    for layer in sorted(found["all"]):
        u = found["U"].get(layer)
        lines.append(f"| {layer} | {found['all'][layer].fmt()} | {u.fmt() if u else ''} |")
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description="the layer rule on the stage 1a sweep")
    parser.add_argument("results", type=Path, nargs="?", default=paths.RESULTS, help="a results folder")
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    parser.add_argument("--choose", action="store_true", help="also write choice.json for the ceiling stage")
    # the orchestrator passes these to every step
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    folder = args.results / "layersweep" / args.model / OBJECTS.name
    table = load_rows(folder)
    found = shares(table)
    choice = choose(found["all"])
    if args.choose:
        files.write_json(folder / "choice.json", choice)
    out = paths.ANALYSIS / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"layers_{args.model}_{OBJECTS.name}.md").write_text("\n".join(report(table, found, choice, args.model)), encoding="utf-8", newline="\n")
    rows = [{"layer": layer, "rows": kind, "share": e.value, "share_low": e.low, "share_high": e.high}
            for kind, by_layer in found.items() for layer, e in sorted(by_layer.items())]
    files.write_csv(out / f"layers_{args.model}_{OBJECTS.name}.csv", rows)
    print(f"layers {args.model}: L1 {choice['L1']}, L2 {choice['L2']} ({'qualified' if choice['qualified'] else 'no layer qualified'})")


if __name__ == "__main__":
    main()
