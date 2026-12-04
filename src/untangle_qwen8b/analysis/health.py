"""Health report of one downloaded run. Every check must pass before any number of the run is read.

Identity checks (A, D, nothing removed, oracle) must hold exactly on the GPU; `--tolerance` relaxes them for the
CPU tests only. The engine check uses the tolerances fixed in README note 4.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import load_rows
from untangle_qwen8b.settings import MAX_NEW_TOKENS, MODELS, OBJECTS, PART1_ACCURACY, PART1_TOLERANCE_POINTS, PROTOCOL

Verdicts = list[tuple[str, bool]]
FULL_PICTURES = 2000


class Report:
    def __init__(self, results: Path, model: str, tolerance: float, part1: Path | None):
        self.results = results
        self.model = model
        self.tolerance = tolerance
        self.part1 = part1
        self.lines: list[str] = []
        self.verdicts: Verdicts = []

    def folder(self, stage: str) -> Path:
        return self.results / stage / self.model / OBJECTS.name

    def check(self, what: str, ok: bool) -> None:
        self.verdicts.append((what, bool(ok)))


def run_summary(r: Report) -> None:
    environment = r.results / "environment.json"
    manifest = r.results / "manifest.json"
    if environment.exists():
        env = files.read_json(environment)
        r.lines += [f"- mode {env.get('mode')}, commit {str(env.get('commit'))[:10]}, gpus {env.get('gpus')}",
                    f"- packages: {env.get('packages')}", ""]
    if manifest.exists():
        r.lines += ["| step | exit codes | minutes | chunks |", "|---|---|---|---|"]
        for step in files.read_json(manifest)["steps"]:
            r.lines.append(f"| {step['step']} | {step.get('exit_codes', step.get('skipped'))} | {step.get('minutes', '')} | {step.get('chunks', '')} |")
            if "exit_codes" in step:
                r.check(f"step {step['step']} exited cleanly", all(code == 0 for code in step["exit_codes"]))
        r.lines.append("")


def data(r: Report) -> None:
    path = r.results / "data.json"
    if not path.exists():
        return
    d = files.read_json(path)
    r.lines += ["## Data", f"- {d['pictures']} pictures from {d['scenes']} scenes, Hugging Face commit {d['hf_commit']}",
                f"- pinned hashes: {d['hashes']}", f"- gold answers scored as exact by the official scorer: {d['gold_exact']:.2%}",
                f"- folds equal the team's folds.csv: {d['folds_equal_team']}", ""]
    r.check("the dataset matches the pinned hashes", d["hashes"] == "verified")
    r.check("every gold answer scores as exact", d["gold_exact"] == 1.0)
    if d["folds_equal_team"] is not None:
        r.check("the folds equal the team's", d["folds_equal_team"])


def finite_and_parsed(r: Report, table: pd.DataFrame, name: str) -> None:
    nonfinite = int(table["logprob"].isna().sum())
    r.lines.append(f"- missing or non-finite log probabilities (must be 0): {nonfinite}")
    r.check(f"{name}: every log p is finite", nonfinite == 0)
    answered = table[table["answer"].notna() & (table["answer"] != "")] if "answer" in table else table.iloc[:0]
    if len(answered):
        parsed = float(answered["parsed"].mean())
        capped = int((answered["new_tokens"] >= MAX_NEW_TOKENS).sum())
        r.lines += [f"- parsed answers: {parsed:.2%}", f"- answers that hit the {MAX_NEW_TOKENS}-token cap: {capped}"]
        r.check(f"{name}: every answer parsed", parsed == 1.0)


def identity(r: Report, table: pd.DataFrame, row: str, plain: str, name: str) -> None:
    """An identity row must equal its plain row: answers and logits."""
    rows = table[table["condition"] == row].set_index("image_id")
    plains = table[table["condition"] == plain].set_index("image_id")
    gap = float(rows["check"].max())
    same = float((rows["answer"] == plains.loc[rows.index, "answer"]).mean())
    r.lines += [f"- largest logit gap {row} vs plain {plain} (must be {'0' if r.tolerance == 0 else f'<= {r.tolerance:g}'}): {gap:.3g}",
                f"- {row} answers equal the plain {plain} answers: {same:.2%}"]
    r.check(f"{name}: {row} equals plain {plain}", gap <= r.tolerance and same == 1.0)


def engine(r: Report, folder: Path, name: str) -> None:
    if not list(folder.glob("engine_*.csv")):
        return
    gaps = pd.concat([pd.DataFrame(files.read_csv(f)) for f in sorted(folder.glob("engine_*.csv"))])
    largest = float(pd.to_numeric(gaps["max_gap"]).max())
    mean = float(pd.to_numeric(gaps["mean_gap"]).max())
    answers = bool((gaps["answers_equal"] == "True").all())
    greedy = bool((gaps["greedy_gold_equal"] == "True").all())
    r.lines += [f"- engine against a full forward pass and plain generate on {len(gaps)} pictures: largest log p gap {largest:.3g} "
                f"(<= {PROTOCOL.engine_max_gap}), largest mean gap {mean:.3g} (<= {PROTOCOL.engine_mean_gap}), "
                f"answers equal: {answers}, greedy-gold equal: {greedy}"]
    r.check(f"{name}: engine within README note 4",
            answers and greedy and largest <= PROTOCOL.engine_max_gap and mean <= PROTOCOL.engine_mean_gap)


def layersweep(r: Report) -> None:
    folder = r.folder("layersweep")
    if not folder.exists():
        return
    table = load_rows(folder)
    conditions = table.groupby("image_id")["condition"].nunique()
    r.lines += [f"## Layer sweep: {table['image_id'].nunique()} pictures from {table['scene_id'].nunique()} scenes",
                f"- conditions per picture: {sorted(set(conditions))} (expected {2 + 2 * len(PROTOCOL.sweep_layers)})"]
    r.check("layer sweep: every picture has every row", set(conditions) == {2 + 2 * len(PROTOCOL.sweep_layers)})
    r.check("layer sweep: validation scenes only", set(table["split"]) == {"validation"})
    finite_and_parsed(r, table, "layer sweep")
    r.lines.append("")


def ceiling(r: Report) -> None:
    folder = r.folder("ceiling")
    if not folder.exists():
        return
    table = load_rows(folder)
    pictures = table["image_id"].nunique()
    r.lines += [f"## Ceiling: {pictures} cluttered pictures from {table['scene_id'].nunique()} scenes"]
    identity(r, table, "A", "cluttered", "ceiling")
    identity(r, table, "D", "clean", "ceiling")
    finite_and_parsed(r, table, "ceiling")
    engine(r, folder, "ceiling")
    plain = table[table["condition"].isin(["clean", "cluttered"])]
    agree = float((plain["greedy_gold"] == plain["exact_match"]).mean())
    r.lines.append(f"- greedy path equals gold agrees with the scorer on the plain rows: {agree:.2%} (reported)")
    cross_run(r, table, pictures)
    r.lines.append("")


def cross_run(r: Report, table: pd.DataFrame, pictures: int) -> None:
    """README note 6: the plain answers and mask counts against Part 1's run of the same model."""
    if r.part1 is not None:
        old = pd.concat([pd.DataFrame(files.read_csv(f)) for f in sorted(r.part1.glob("chunk_*.csv"))])
        for plain in ["clean", "cluttered"]:
            ours = table[table["condition"] == plain].drop_duplicates("image_id").set_index("image_id")
            theirs = old[old["condition"] == plain].drop_duplicates("image_id").set_index("image_id").loc[ours.index]
            agree = float((ours["answer"] == theirs["answer"]).mean())
            r.lines.append(f"- plain {plain} answers equal Part 1's: {agree:.2%}")
            r.check(f"cross-run: plain {plain} answers match Part 1 on at least 99% of pictures", agree >= 0.99)
        ours = table.drop_duplicates("image_id").set_index("image_id")
        theirs = old.drop_duplicates("image_id").set_index("image_id").loc[ours.index]
        same = all((ours[c].astype(int) == theirs[c].astype(int)).all() for c in ["n_object", "n_background", "n_clutter"])
        r.lines.append(f"- square counts per picture equal Part 1's: {same}")
        r.check("cross-run: square counts equal Part 1's", same)
        return
    published = PART1_ACCURACY.get(r.model)
    if published is None or pictures < FULL_PICTURES:
        r.lines.append("- cross-run check against Part 1: not judged (no Part 1 answers given, or not a full run)")
        return
    ours = table[table["condition"] == "cluttered"].groupby("version")["exact_match"].mean() * 100
    ours["clean"] = table[table["condition"] == "clean"].drop_duplicates("scene_id")["exact_match"].mean() * 100
    for version, value in published.items():
        r.lines.append(f"- plain {version} accuracy {ours[version]:.1f}% against Part 1's {value:.1f}%")
        r.check(f"cross-run: {version} accuracy within {PART1_TOLERANCE_POINTS} point of Part 1",
                abs(ours[version] - value) <= PART1_TOLERANCE_POINTS)


SECTIONS: list[Callable[[Report], None]] = [run_summary, data, layersweep, ceiling]


def main() -> None:
    parser = argparse.ArgumentParser(description="health report of one downloaded run")
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    parser.add_argument("--name", default=None, help="name of the report file")
    parser.add_argument("--tolerance", type=float, default=0.0, help="identity-check tolerance; CPU tests only")
    parser.add_argument("--part1", type=Path, default=None, help="Part 1's swap result folder for the same model")
    args = parser.parse_args()
    r = Report(args.results, args.model, args.tolerance, args.part1)
    r.lines = [f"# Run checks: {args.results.name} ({args.model})", ""]
    for section in SECTIONS:
        section(r)
    passed = all(ok for _, ok in r.verdicts)
    r.lines += ["## Verdict", ""] + [f"- {'PASS' if ok else 'FAIL'}: {what}" for what, ok in r.verdicts]
    r.lines += ["", f"**{'All checks pass.' if passed else 'At least one check failed: read no result.'}**", ""]
    out = paths.ANALYSIS / "checks"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name or args.results.name}.md").write_text("\n".join(r.lines), encoding="utf-8", newline="\n")
    print("\n".join(r.lines))


if __name__ == "__main__":
    main()
