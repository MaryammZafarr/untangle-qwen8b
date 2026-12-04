"""Stage 2 tables and gate G2 (RULES section 6): the MLP denoiser against A on the validation scenes.

G2 passes if the MLP's accuracy gain over A is above 0 as a point estimate AND the 95% range of its log p gain is
above 0. The denoiser is the best any per-token edit at this layer is expected to do, so a fail stops the SAE work.
"""

import argparse
from pathlib import Path

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import compare, flat, load_rows, markdown, wide
from untangle_qwen8b.settings import MODELS, OBJECTS

CLUTTERED_RUNS = ["nothing", "oracle", "lin_a", "lin_b", "mlp", "mlp_random"]
CLEAN_RUNS = ["nothing", "lin_a", "lin_b", "mlp"]


def results_tables(results: Path, model: str):
    table = load_rows(results / "eval_editors" / model / OBJECTS.name)
    return wide(table[table["version"] != "clean"]), wide(table[table["version"] == "clean"])


def gate(cluttered) -> dict:
    row = compare(cluttered, ["mlp"], "cluttered", top="clean")[0]
    return {"row": row, "pass": row.minus_base.value > 0 and row.logp_minus_base.low > 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="stage 2 tables and gate G2")
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    args = parser.parse_args()
    cluttered, clean = results_tables(args.results, args.model)
    fit_folder = args.results / "editors" / args.model / OBJECTS.name
    summary = files.read_json(fit_folder / "summary.json")
    layer = summary["layer"]
    g2 = gate(cluttered)
    verdict = "pass" if g2["pass"] else "fail"
    lines = [f"# Cheap editors at layer {layer} (stage 2): {args.model} on {OBJECTS.name}", "",
             f"{len(cluttered)} cluttered and {len(clean)} clean validation pictures from {cluttered['scene_id'].nunique()} scenes. "
             "Each editor sees only the cluttered notes and removes its predicted leak from all 256 image tokens at the "
             "edit layer. A is the plain cluttered picture, clean the plain clean one. Ranges: 95%, scene resamples.", "",
             "## Gate G2 (RULES section 6, fixed before any data)", "",
             f"MLP denoiser against A: accuracy {g2['row'].minus_base.fmt()} points (point estimate must be above 0), "
             f"log p {g2['row'].logp_minus_base.fmt(1, 2)} nats (range must be above 0) -> **{verdict}**", "",
             "## Settings chosen on validation (rule 9.4)", "",
             f"{summary['train_pairs']:,} training pairs from {summary['train_scenes']} scenes; type weights "
             + ", ".join(f"{k} {v:.3g}" for k, v in summary["type_weights"].items())
             + f"; a quiet edit stays below {summary['quiet_limit']:.4g} on clean tokens; MLP stopped at epoch {summary['mlp_epochs']}.", "",
             "| editor | setting | validation leak loss | mean edit on clean tokens | quiet | chosen |", "|---|---|---|---|---|---|"]
    for r in files.read_csv(fit_folder / f"layer{layer}" / "fit.csv"):
        lines.append(f"| {r['family']} | {r['setting']} | {float(r['val_leak_loss']):.4f} | {float(r['clean_edit']):.4g} | {r['quiet']} | "
                     f"{'yes' if r['chosen'] == 'True' else ''} |")
    lines += ["", "## Leak at the edit layer by square type (training scenes)", "",
              "| version | type | tokens | mean squared leak | mean 1 − cos | share of the squared leak % |", "|---|---|---|---|---|---|"]
    for r in files.read_csv(fit_folder / f"layer{layer}" / "leak.csv"):
        if r["scenes"] == "train":
            lines.append(f"| {r['version']} | {r['type']} | {int(r['tokens']):,} | {float(r['mean_sq_leak']):.4g} | "
                         f"{float(r['mean_one_minus_cos']):.4f} | {100 * float(r['energy_share']):.1f} |")
    lines.append("")
    records = []
    for version in ["pooled"] + list(OBJECTS.versions[1:]):
        subset = cluttered if version == "pooled" else cluttered[cluttered["version"] == version]
        if subset.empty:
            continue
        result = compare(subset, CLUTTERED_RUNS, "cluttered", top="clean")
        lines += [f"## Cluttered pictures, {version}", ""] + markdown(result, "A") + [""]
        records += flat(result, pictures="cluttered", version=version)
    result = compare(clean, CLEAN_RUNS, "clean")
    lines += ["## Clean pictures (an edit must not make them worse)", ""] + markdown(result, "plain clean") + [""]
    records += flat(result, pictures="clean", version="clean")
    out = paths.ANALYSIS / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"editors_{args.model}_{OBJECTS.name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    files.write_csv(out / f"editors_{args.model}_{OBJECTS.name}.csv", records)
    print(f"editors {args.model}: {len(cluttered)} cluttered pictures, gate G2 {verdict}")


if __name__ == "__main__":
    main()
