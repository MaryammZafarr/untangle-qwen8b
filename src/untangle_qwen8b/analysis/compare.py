"""8B against 4B: which run closed more of the gap, and the facts that bear on why.

Inputs: this repo's test headline for 8B (analysis/stats/test_headline_qwen8b.csv) and the team's 4B headline in the
same columns (quantity, value, low, high; reference/team_4b_headline_template.csv shows the quantities). When the
team's per-picture test rows are given in this repo's row layout (conditions sae, cluttered, clean), the difference
in gap closed is bootstrapped over the shared scenes (same scenes and folds in both runs); otherwise an approximate
unpaired range is given and labelled as such.

Read the bridge verdict first (analysis/stats/bridge_qwen4b_objects.md): only if it holds do differences between the
runs speak about the models rather than the implementations.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import Estimate, SceneSums, load_rows, wide
from untangle_qwen8b.settings import OBJECTS, PART1_CONTEXT


def headline(path: Path) -> dict[str, Estimate]:
    return {r["quantity"]: Estimate(float(r["value"]), float(r["low"]), float(r["high"])) for r in files.read_csv(path)}


def unpaired(a: Estimate, b: Estimate) -> Estimate:
    """a - b with a normal-approximation range from the two 95% ranges (approximate: the runs share scenes)."""
    se = np.hypot((a.high - a.low) / 3.92, (b.high - b.low) / 3.92)
    d = a.value - b.value
    return Estimate(d, d - 1.96 * se, d + 1.96 * se)


def paired_gap_difference(ours: pd.DataFrame, theirs: pd.DataFrame) -> Estimate:
    """Gap closed (8B) minus gap closed (4B), resampling the shared scenes together."""
    shared = sorted(set(ours["scene_id"]) & set(theirs["scene_id"]))
    ours, theirs = ours[ours["scene_id"].isin(shared)], theirs[theirs["scene_id"].isin(shared)]
    s8, s4 = SceneSums(ours["scene_id"].to_numpy()), SceneSums(theirs["scene_id"].to_numpy())
    assert (s8.scenes == s4.scenes).all()
    def parts(frame, sums):
        a = frame["cluttered"].to_numpy(float)
        return sums(frame["sae"].to_numpy(float) - a), sums(frame["clean"].to_numpy(float) - a)
    n8, d8 = parts(ours, s8)
    n4, d4 = parts(theirs, s4)
    draws = s8.resamples
    with np.errstate(divide="ignore", invalid="ignore"):
        values = n8[draws].sum(1) / d8[draws].sum(1) - n4[draws].sum(1) / d4[draws].sum(1)
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return Estimate(n8.sum() / d8.sum() - n4.sum() / d4.sum(), float(low), float(high))


def main() -> None:
    parser = argparse.ArgumentParser(description="8B against 4B")
    parser.add_argument("--ours", type=Path, default=paths.ANALYSIS / "stats" / "test_headline_qwen8b.csv")
    parser.add_argument("--team", type=Path, required=True, help="the team's 4B headline in the same columns")
    parser.add_argument("--ours-rows", type=Path, default=None, help="this repo's eval_test folder for 8B")
    parser.add_argument("--team-rows", type=Path, default=None, help="the team's per-picture 4B test rows, this repo's layout")
    parser.add_argument("--model", default="qwen8b")
    args = parser.parse_args()
    a, b = headline(args.ours), headline(args.team)
    lines = ["# 8B against 4B: the test side by side", "",
             "Both runs follow the same frozen rules, scenes and folds; each made its own choices on its own validation scenes. "
             "Ranges: 95%, scene resamples. Read the bridge verdict first.", ""]
    bridge = paths.ANALYSIS / "stats" / "bridge_qwen4b_objects.md"
    if bridge.exists():
        verdict = [line for line in bridge.read_text(encoding="utf-8").splitlines() if line.startswith("**")]
        lines += [f"Bridge verdict: {verdict[-1] if verdict else 'not found'}", ""]
    lines += ["| quantity | Qwen3-VL-8B (this repo) | Qwen3-VL-4B (team) | 8B − 4B |", "|---|---|---|---|"]
    for quantity in [q for q in a if q in b]:
        diff = unpaired(a[quantity], b[quantity])
        lines.append(f"| {quantity} | {a[quantity].fmt()} | {b[quantity].fmt()} | {diff.fmt()} (approximate, unpaired) |")
    if args.ours_rows is not None and args.team_rows is not None:
        ours = wide(load_rows(args.ours_rows).query("version != 'clean'"))
        theirs = wide(load_rows(args.team_rows).query("version != 'clean'"))
        lines += ["", f"Paired over the shared scenes: gap closed, 8B minus 4B = **{paired_gap_difference(ours, theirs).fmt()} %**."]
    c8, c4 = PART1_CONTEXT["qwen8b"], PART1_CONTEXT["qwen4b"]
    lines += ["", "## Context from Part 1 (plain accuracy %, all 500 scenes)", "",
              "| | 8B | 4B |", "|---|---|---|"]
    for key in ["clean"] + list(OBJECTS.versions[1:]):
        lines.append(f"| {key} | {c8[key]:.1f} | {c4[key]:.1f} |")
    lines.append(f"| share of the clean gap won back by restoring untouched squares (B − A)/(D − A) % | {c8['B_share']:.1f} | {c4['B_share']:.1f} |")
    lines += ["", "Things that bear on a difference (facts, not conclusions):",
              f"- 8B starts with less to win: its clean gap pooled over versions is about "
              f"{c8['clean'] - np.mean([c8[v] for v in OBJECTS.versions[1:]]):.1f} points against 4B's "
              f"{c4['clean'] - np.mean([c4[v] for v in OBJECTS.versions[1:]]):.1f}, so gap closed (a share) is the fair comparison.",
              f"- Text traps hurt 8B far less ({c8['text_traps']:.1f}% against {c4['text_traps']:.1f}%), so the pooled numbers weigh "
              "the versions differently; compare the per-version rows.",
              f"- In Part 1, restoring the untouched squares won back more of 8B's gap ({c8['B_share']:.1f}% against {c4['B_share']:.1f}%): "
              "more of 8B's harm sat in the leak, which is what the edit targets.", ""]
    out = paths.ANALYSIS / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare_qwen8b_qwen4b.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
