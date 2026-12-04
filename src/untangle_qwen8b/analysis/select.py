"""Stage 3 tables and the choice of k, alpha and the layer (rule 9.8), with the frozen-settings proposal for the test.

Rule 9.8: among the sweep rows on the cluttered validation pictures, the highest accuracy; ties go to the larger log p
gain, then to layer L1. The proposal (analysis/stats/frozen_proposal_<model>.json) is copied to frozen/ and
committed before the test is run.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import compare, flat, has_rows, load_rows, markdown, wide
from untangle_qwen8b.settings import MODELS, OBJECTS, PROTOCOL

SWEEP_ROW = re.compile(r"^sae(\d+)_k(\w+)_a(-?[\d.]+)$")


def choose(pooled: dict, sweep: list[str], first_layer: int) -> str:
    return max(sweep, key=lambda n: (pooled[n].accuracy.value, pooled[n].logp_minus_base.value, n.startswith(f"sae{first_layer}_")))


def grid_lines(results: Path, model: str) -> list[str]:
    lines = ["| layer | setting | epochs | validation leak loss (or rebuild) | mean edit on clean tokens (quiet below) | "
             "share of clean variance left | dead task % | dead clutter % | clean tokens with clutter active % | "
             "leak explained object / background / clutter % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for path in sorted((results / "sae" / model / OBJECTS.name).glob("layer*/sae_*.json")):
        f = files.read_json(path)
        if f["setting"]["clutter"]:
            lines.append(f"| {f['layer']} | {f['name']} | {f['epochs']} | {f['val_leak_loss']:.4f} | {f['clean_edit']:.4g} ({f['quiet_limit']:.4g}) | "
                         f"{f['clean_left']:.3f} | {100 * f['dead_task']:.1f} | {100 * f['dead_clutter']:.1f} | {100 * f['clutter_active_clean']:.1f} | "
                         f"{100 * f['leak_explained_object']:.1f} / {100 * f['leak_explained_background']:.1f} / {100 * f['leak_explained_clutter']:.1f} |")
        else:
            lines.append(f"| {f['layer']} | {f['name']} | {f['epochs']} | rebuild {f['val_score']:.4f} | | {f['clean_left']:.3f} | "
                         f"{100 * f['dead_task']:.1f} | | | |")
    return lines


def ranking_lines(results: Path, model: str, layer: int) -> list[str]:
    rank = pd.DataFrame(files.read_csv(results / "sae" / model / OBJECTS.name / f"layer{layer}" / "rank.csv"))
    top = rank[rank["rank"] != ""].head(PROTOCOL.rank_check).copy()
    folder = results / "ablate" / model / OBJECTS.name
    direct = pd.Series(dtype=float)
    if has_rows(folder):
        ablation = load_rows(folder)
        direct = ablation[ablation["layer"].astype(int) == layer].groupby("slot")["logprob_gain"].apply(lambda v: pd.to_numeric(v).mean())
    top["direct"] = top["slot"].map(lambda s: direct.get(s, float("nan")))
    rho = spearmanr(top["gain"].astype(float), top["direct"].astype(float)).statistic if len(top) > 1 else float("nan")
    lines = [f"## Ranking at layer {layer}: top {len(top)} candidates, attribution against direct ablation (Spearman {rho:.2f})", "",
             "| rank | slot | attribution gain (nats) | direct ablation gain (nats) | mean on cluttered tokens | mean on clean tokens |",
             "|---|---|---|---|---|---|"]
    for _, r in top.iterrows():
        lines.append(f"| {r['rank']} | {r['slot']} | {float(r['gain']):+.4f} | {float(r['direct']):+.4f} | "
                     f"{float(r['cluttered_mean']):.4f} | {float(r['clean_mean']):.4f} |")
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description="stage 3 tables and the rule 9.8 choice")
    parser.add_argument("results", type=Path, nargs="?", default=paths.RESULTS)
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    parser.add_argument("--editors", type=Path, default=None, help="results folder of the editors session (default: the same)")
    # the probe runs this as a step of the run, which passes these to every step
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    choice = files.read_json(args.results / "sae" / args.model / OBJECTS.name / "choice.json")
    layers_file = args.results / "layersweep" / args.model / OBJECTS.name / "choice.json"
    layers = files.read_json(layers_file if layers_file.exists() else paths.ROOT / "frozen" / f"{args.model}_layers.json")
    editors = files.read_json((args.editors or args.results) / "editors" / args.model / OBJECTS.name / "summary.json")
    table = load_rows(args.results / "eval_sweep" / args.model / OBJECTS.name)
    cluttered, clean = wide(table[table["version"] != "clean"]), wide(table[table["version"] == "clean"])
    sweep = sorted({c for c in table["condition"] if SWEEP_ROW.match(c)})
    oracles = sorted(c for c in table["condition"].unique() if c.startswith("oracle"))
    pooled = {r.run: r for r in compare(cluttered, ["nothing"] + oracles + sweep, "cluttered", top="clean")}
    best = choose(pooled, sweep, layers["L1"])
    layer, k, alpha = SWEEP_ROW.match(best).groups()
    layer, k, alpha = int(layer), (k if k == "all" else int(k)), float(alpha)
    sae_fit = files.read_json(args.results / "sae" / args.model / OBJECTS.name / f"layer{layer}" / f"sae_{choice['partitioned']}.json")
    plain_fit = files.read_json(args.results / "sae" / args.model / OBJECTS.name / f"layer{layers['L1']}" / f"sae_{choice['plain']}.json")
    proposal = {
        "model": args.model, "layer": layer, "k": k, "alpha": alpha,
        "partitioned": {"setting": sae_fit["setting"], "epochs": sae_fit["epochs"]},
        "plain": {"setting": plain_fit["setting"], "epochs": plain_fit["epochs"], "fitted_at_layer": layers["L1"]},
        "lin_a": editors["chosen"]["lin_a"]["setting"], "lin_b": editors["chosen"]["lin_b"]["setting"],
        "mlp_epochs": editors["mlp_epochs"], "editors_fitted_at_layer": editors["layer"],
        "validation": {"accuracy": pooled[best].accuracy.value, "minus_A": pooled[best].minus_base.value,
                       "logp_minus_A": pooled[best].logp_minus_base.value},
    }
    lines = [f"# Autoencoders and the sweep (stage 3): {args.model} on {OBJECTS.name}", "",
             f"{len(cluttered)} cluttered and {len(clean)} clean validation pictures from {cluttered['scene_id'].nunique()} scenes. "
             "A sweep row switches off the top k ranked clutter slots (or every clutter slot) of the chosen partitioned SAE at one "
             "layer, keeping the share alpha of each (rule 9.1). Ranges: 95%, scene resamples.", "",
             "## Choice (rule 9.8, fixed before any data)", "",
             f"Highest validation accuracy, ties to the larger log p gain, then to layer {layers['L1']}: **{best}**, so layer {layer}, "
             f"k = {k}, alpha = {alpha:g}. Accuracy {100 * pooled[best].accuracy.value:.1f}%, {100 * pooled[best].minus_base.value:+.1f} "
             f"points over A, log p {pooled[best].logp_minus_base.value:+.2f} nats.", ""]
    if layer != layers["L1"]:
        lines += [f"**Note:** the chosen layer is L2 ({layer}). The cheap editors and the plain SAE were fitted at L1 ({layers['L1']}); "
                  "how they enter the test at L2 must be settled (and logged) before the test.", ""]
    lines += ["## Autoencoders (rule 9.4)", "",
              f"Chosen partitioned setting **{choice['partitioned']}** ({'quiet' if choice['partitioned_quiet'] else 'no setting was quiet, so the quietest was taken'}); "
              f"chosen plain setting **{choice['plain']}**. Candidate clutter slots per layer: "
              + ", ".join(f"layer {l} {n}" for l, n in choice["candidates"].items()) + ".", ""] + grid_lines(args.results, args.model) + [""]
    for layer_number in (layers["L1"], layers["L2"]):
        lines += ranking_lines(args.results, args.model, layer_number)
    lines += ["## Cluttered pictures, pooled", ""] + markdown(list(pooled.values()), "A") + [""]
    records = flat(list(pooled.values()), pictures="cluttered", version="pooled")
    for version in OBJECTS.versions[1:]:
        subset = cluttered[cluttered["version"] == version]
        if subset.empty:
            continue
        runs = list(dict.fromkeys(["nothing"] + oracles + [best, f"sae{layers['L1']}_kall_a0", f"sae{layers['L2']}_kall_a0"]))
        result = compare(subset, runs, "cluttered", top="clean")
        lines += [f"## Cluttered pictures, {version} (the chosen row and the full clutter edits)", ""] + markdown(result, "A") + [""]
        records += flat(result, pictures="cluttered", version=version)
    result = compare(clean, ["nothing"] + sweep, "clean")
    lines += ["## Clean pictures (reported; the choice uses the cluttered pictures only)", ""] + markdown(result, "plain clean") + [""]
    records += flat(result, pictures="clean", version="clean")
    out = paths.ANALYSIS / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"sweep_{args.model}_{OBJECTS.name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    files.write_csv(out / f"sweep_{args.model}_{OBJECTS.name}.csv", records)
    files.write_json(out / f"frozen_proposal_{args.model}.json", proposal)
    print(f"sweep {args.model}: chosen {best} (layer {layer}, k {k}, alpha {alpha:g})")


if __name__ == "__main__":
    main()
