"""The test (RULES sections 2 to 5 and 8), read once, after the health report passes.

Primary: gap closed = (acc_SAE - acc_A) / (acc_D - acc_A) over the cluttered pictures of the 425 scenes outside
validation, pooled over versions; success if its 95% range (scene resamples) is above 0.
Required to credit the clutter slots: SAE minus the norm-matched random edit, 95% range of the accuracy difference
above 0. The outcome table of RULES section 5 gives the reading.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import Estimate, SceneSums, compare, flat, load_rows, markdown, wide
from untangle_qwen8b.settings import MODELS, OBJECTS, PROTOCOL

ROWS = ["nothing", "sae", "sae_random", "sae_random_slots", "lin_a", "lin_b", "plain_sae", "mlp", "sae_untouched"]
CLEAN_ROWS = ["nothing", "sae", "sae_random", "sae_random_slots", "lin_a", "lin_b", "plain_sae", "mlp"]
CLEAN_LIMIT_POINTS = 2.0


def outcome(gap: Estimate, vs_random: Estimate, vs_linear: list[Estimate], ceiling: Estimate) -> str:
    """RULES section 5."""
    if gap.low > 0 and vs_random.low > 0:
        if all(e.low > 0 for e in vs_linear):
            return "Gap closed above 0, beats the random edit, beats the linear editors: sparse clutter slots untangle the clutter. RQ3: yes."
        return ("Gap closed above 0, beats the random edit, about equal to the linear editors: the clutter sits in a low-rank linear "
                "subspace; the SAE adds names, not accuracy. RQ3: yes, said plainly.")
    if gap.low > 0:
        return "Gap closed above 0, does not beat the random edit: edits help, but not through the clutter features. RQ3: not shown."
    if ceiling.low > 0:
        return "Gap closed not above 0, ceiling clearly above A: removable in principle; this editor failed. Report it, then try two layers."
    return "Ceiling not above A: a one-layer edit cannot fix it (gate G1 should have stopped the work)."


def ceiling_shares(cluttered: pd.DataFrame, ceiling_rows: pd.DataFrame, layer: int) -> dict[str, Estimate]:
    """Share of the one-layer ceiling reached on the same pictures: SAE against cutL_all, untouched-only against cutL_U."""
    top = wide(ceiling_rows[ceiling_rows["image_id"].isin(cluttered["image_id"])]).set_index("image_id")
    frame = cluttered.set_index("image_id")
    sums = SceneSums(frame["scene_id"].to_numpy())
    a = frame["cluttered"].to_numpy(float)
    out = {}
    for row, cut in [("sae", f"cut{layer}_all"), ("sae_untouched", f"cut{layer}_U")]:
        c = top.loc[frame.index, cut].to_numpy(float)
        out[row] = sums.ratio(frame[row].to_numpy(float) - a, c - a)
    return out


def counting(table: pd.DataFrame) -> list[str]:
    lines = ["| row | over-count % | under-count % |", "|---|---|---|"]
    cluttered = table[table["version"] != "clean"]
    for row in ["cluttered", "clean"] + ROWS:
        part = cluttered[cluttered["condition"] == row]
        if len(part):
            lines.append(f"| {row} | {100 * (part['total_bias'] > 0).mean():.1f} | {100 * (part['total_bias'] < 0).mean():.1f} |")
    return lines


def probe_accuracy(features: np.ndarray, versions: np.ndarray, scenes: np.ndarray) -> float:
    """Part 1's probe 2: standardised features, logistic regression with C = 1, folds grouped by scene (chance 25%)."""
    splits = min(5, len(np.unique(scenes)))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return float(cross_val_score(model, features, versions, groups=scenes, cv=GroupKFold(splits)).mean())


def mechanism(results: Path, model: str) -> list[str]:
    folders = sorted((results / "test" / model / OBJECTS.name).glob("fold*"))
    leak = pd.concat([pd.DataFrame(files.read_csv(f / "leak_left.csv")).assign(fold=f.name) for f in folders])
    leak["tokens"] = leak["tokens"].astype(int)
    leak["total"] = leak["mean_one_minus_cos"].astype(float) * leak["tokens"]
    pooled = leak.groupby(["type", "when"])[["total", "tokens"]].sum()
    lines = ["## Mechanism checks (RULES section 8; offline, from the saved activations)", "",
             "| square type | 1 − cos(h, h_c) before | 1 − cos(h′, h_c) after |", "|---|---|---|"]
    for kind in ["object", "background", "clutter"]:
        before = pooled.loc[(kind, "before")]
        after = pooled.loc[(kind, "after")]
        lines.append(f"| {kind} | {before['total'] / before['tokens']:.4f} | {after['total'] / after['tokens']:.4f} |")
    parts = [np.load(f / "mechanism.npz") for f in folders]
    scenes = np.concatenate([p["scene_id"] for p in parts])
    versions = np.concatenate([p["version"] for p in parts])
    accuracy = {when: probe_accuracy(np.concatenate([p[when] for p in parts]).astype(np.float32), versions, scenes)
                for when in ("before", "after")}
    activity = [files.read_json(f / "clutter_on_clean.json") for f in folders]
    lines += ["", f"- Probe 2 (which clutter version, from the change on untouched squares; chance 25%): "
              f"{100 * accuracy['before']:.1f}% on h − h_c, {100 * accuracy['after']:.1f}% on h′ − h_c ({len(versions)} pictures).",
              f"- Clutter-block activity on the clean pictures' tokens: mean L1 {np.mean([a['mean_l1'] for a in activity]):.4g}, "
              f"share of tokens with any clutter slot active {100 * np.mean([a['share_active'] for a in activity]):.1f}%.", ""]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="the test, read once")
    parser.add_argument("results", type=Path, help="results folder with the test (eval_test, test)")
    parser.add_argument("--ceiling", type=Path, default=None, help="results folder of stage 1 (default: the same)")
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    args = parser.parse_args()
    table = load_rows(args.results / "eval_test" / args.model / OBJECTS.name)
    cluttered, clean = wide(table[table["version"] != "clean"]), wide(table[table["version"] == "clean"])
    fold_summary = files.read_json(next((args.results / "test" / args.model / OBJECTS.name).glob("fold*/summary.json")))
    layer = fold_summary["layer"]
    ceiling_rows = load_rows((args.ceiling or args.results) / "ceiling" / args.model / OBJECTS.name)

    pooled = {r.run: r for r in compare(cluttered, ROWS, "cluttered", top="clean")}
    gap = pooled["sae"].share
    vs_random = compare(cluttered, ["sae"], "sae_random")[0].minus_base
    vs_linear = [compare(cluttered, ["sae"], base)[0].minus_base for base in ("lin_a", "lin_b")]
    cut = compare(cluttered.merge(wide(ceiling_rows)[["image_id", f"cut{layer}_all", f"cut{layer}_all_lp"]], on="image_id"),
                  [f"cut{layer}_all"], "cluttered", top="clean")[0]
    reading = outcome(gap, vs_random, vs_linear, cut.minus_base)
    shares = ceiling_shares(cluttered, ceiling_rows, layer)
    clean_rows = {r.run: r for r in compare(clean, CLEAN_ROWS, "clean")}
    # accuracy drop on clean pictures = plain clean minus edited clean; its upper end must stay below 2 points
    drop_upper = {row: -100 * r.minus_base.low for row, r in clean_rows.items()}

    lines = [f"# The test (stage 4): {args.model} on {OBJECTS.name}, edit at layer {layer}", "",
             f"{len(cluttered)} cluttered and {len(clean)} clean pictures from {cluttered['scene_id'].nunique()} scenes outside "
             f"validation, each edited only by its own fold's editors ({PROTOCOL.folds}-fold cross-fit). Ranges: 95%, "
             f"{PROTOCOL.boot:,} scene resamples.", "",
             "## Primary test (RULES section 2)", "",
             f"Gap closed by the SAE edit: **{gap.fmt()} %** -> **{'success' if gap.low > 0 else 'not shown'}** (the range must be above 0).", "",
             "## Required comparison (RULES section 3)", "",
             f"SAE minus the norm-matched random edit: {vs_random.fmt()} points -> **{'pass' if vs_random.low > 0 else 'fail'}** (range above 0).", "",
             "## Reading (RULES section 5)", "",
             f"- SAE minus lin_a: {vs_linear[0].fmt()} points; SAE minus lin_b: {vs_linear[1].fmt()} points",
             f"- ceiling on the same pictures, cut{layer}_all minus A: {cut.minus_base.fmt()} points", "", f"**{reading}**", "",
             "## Reported alongside (RULES section 4)", "",
             f"- Share of the ceiling reached: SAE against `cut{layer}_all` {shares['sae'].fmt()} %; untouched-only edit against "
             f"`cut{layer}_U` {shares['sae_untouched'].fmt()} %.",
             f"- Clean pictures: the upper end of the accuracy drop's range is {drop_upper['sae']:.1f} points for the SAE edit "
             f"(must stay below {CLEAN_LIMIT_POINTS:g}) -> **{'pass' if drop_upper['sae'] < CLEAN_LIMIT_POINTS else 'fail'}**.", "",
             "### Cluttered pictures, pooled", ""] + markdown(list(pooled.values()), "A") + [""]
    records = flat(list(pooled.values()), pictures="cluttered", version="pooled", group="outside validation")
    for version in OBJECTS.versions[1:]:
        subset = cluttered[cluttered["version"] == version]
        if len(subset):
            result = compare(subset, ROWS, "cluttered", top="clean")
            lines += [f"### Cluttered pictures, {version} (McNemar against A)", ""] + markdown(result, "A") + [""]
            records += flat(result, pictures="cluttered", version=version, group="outside validation")
    official = cluttered[cluttered["split"] == "test"]
    if len(official):
        result = compare(official, ROWS, "cluttered", top="clean")
        lines += [f"### The official {official['scene_id'].nunique()}-scene test split alone", ""] + markdown(result, "A") + [""]
        records += flat(result, pictures="cluttered", version="pooled", group="test split")
    lines += ["### Clean pictures (an edit must not make them worse)", ""] + markdown(list(clean_rows.values()), "plain clean") + [""]
    records += flat(list(clean_rows.values()), pictures="clean", version="clean", group="outside validation")
    lines += ["### Over- and under-counting (cluttered pictures)", ""] + counting(table) + [""] + mechanism(args.results, args.model)
    headline = [{"quantity": name, "value": e.value, "low": e.low, "high": e.high} for name, e in [
        ("gap_closed", gap), ("sae_minus_random", vs_random), ("sae_minus_lin_a", vs_linear[0]), ("sae_minus_lin_b", vs_linear[1]),
        ("ceiling_share_all", shares["sae"]), ("ceiling_share_untouched", shares["sae_untouched"])]]
    headline += [{"quantity": f"gap_closed_{v}", "value": r["share"], "low": r["share_low"], "high": r["share_high"]}
                 for r in records if r["run"] == "sae" and r["pictures"] == "cluttered" and r["group"] == "outside validation"
                 and r["version"] != "pooled" for v in [r["version"]]]
    out = paths.ANALYSIS / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"test_{args.model}_{OBJECTS.name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    files.write_csv(out / f"test_{args.model}_{OBJECTS.name}.csv", records)
    files.write_csv(out / f"test_headline_{args.model}.csv", headline)
    print(f"test {args.model}: gap closed {gap.fmt()} %, SAE minus random {vs_random.fmt()} points. {reading}")


if __name__ == "__main__":
    main()
