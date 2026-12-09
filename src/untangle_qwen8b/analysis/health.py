"""Health report of one downloaded run. Every check must pass before any number of the run is read.

Identity checks (A, D, nothing removed, oracle) must hold exactly on the GPU; `--tolerance` relaxes them for the
CPU tests only. The engine check uses the tolerances fixed in README note 4.
"""

import argparse
import math
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import has_rows, load_rows
from untangle_qwen8b.settings import MAX_NEW_TOKENS, MODELS, OBJECTS, PART1_ACCURACY, PART1_TOLERANCE_POINTS, PROTOCOL

Verdicts = list[tuple[str, bool]]
FULL_PICTURES = 2000


class Report:
    def __init__(self, results: Path, model: str, tolerance: float, part1: Path | None, ceiling: Path | None = None):
        self.results = results
        self.model = model
        self.tolerance = tolerance
        self.part1 = part1
        # the results folder of the stage 1 run, when the ceiling was run in another session
        self.ceiling = ceiling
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
    r.lines += ["## Data", f"- {d['pictures']} pictures from {d['scenes']} scenes, {d['source'] or 'already on disk'}",
                f"- pinned hashes: {d['hashes']}", f"- scorer: {d.get('scorer_source', 'not recorded')}",
                f"- gold answers scored as exact by the official scorer: {d['gold_exact']:.2%}",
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
    # README note 4: the mean gap over all rows; files from before the rows column had the same rows per picture
    rows = pd.to_numeric(gaps["rows"]) if "rows" in gaps else pd.Series(1.0, index=gaps.index)
    per_picture = pd.to_numeric(gaps["mean_gap"])
    mean = float((per_picture * rows).sum() / rows.sum())
    answers = bool((gaps["answers_equal"] == "True").all())
    greedy = bool((gaps["greedy_gold_equal"] == "True").all())
    r.lines += [f"- engine against a full forward pass and plain generate on {len(gaps)} pictures: largest log p gap {largest:.3g} "
                f"(<= {PROTOCOL.engine_max_gap}), mean gap over all {int(rows.sum()) if 'rows' in gaps else 'their'} rows "
                f"{mean:.3g} (<= {PROTOCOL.engine_mean_gap}; largest per-picture mean {per_picture.max():.3g}, reported), "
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


def acts(r: Report) -> None:
    folder = r.folder("acts")
    if not folder.exists():
        return
    table = load_rows(folder)
    repeat = float(pd.to_numeric(table["repeat_gap"]).max())
    nonfinite = int(pd.to_numeric(table["nonfinite"]).sum())
    r.lines += [f"## Activations: {len(table)} scenes at layers {table['layers'].iloc[0]}",
                f"- largest difference between two passes of the same clean picture (must be 0): {repeat:.3g}",
                f"- non-finite values (must be 0): {nonfinite}", ""]
    r.check("activations: two passes of the same clean picture are identical", repeat == 0)
    r.check("activations: no non-finite values", nonfinite == 0)


def editor_fit(r: Report) -> None:
    path = r.folder("editors") / "summary.json"
    if not path.exists():
        return
    s = files.read_json(path)
    r.lines += [f"## Editors fitted at layer {s['layer']} on {s['train_scenes']} training scenes ({s['train_pairs']:,} pairs)"]
    for family, chosen in s["chosen"].items():
        quiet = "quiet" if chosen["quiet"] else "not quiet: no setting was quiet, so the quietest was taken (rule 9.4)"
        r.lines.append(f"- {family}: {chosen['setting']}, validation leak loss {chosen['val_leak_loss']:.4f}, "
                       f"mean edit on clean tokens {chosen['clean_edit']:.4g} ({quiet})")
        r.check(f"editors: {family} validation numbers are finite",
                all(math.isfinite(v) for v in (chosen["val_leak_loss"], chosen["clean_edit"])))
    r.lines.append("")


def evaluations(r: Report) -> None:
    for folder in sorted(r.results.glob(f"eval_*/{r.model}/{OBJECTS.name}")):
        name = folder.parent.parent.name
        table = load_rows(folder)
        r.lines.append(f"## Evaluation {name}: {table['image_id'].nunique()} pictures from {table['scene_id'].nunique()} scenes")
        nothing = table[table["condition"] == "nothing"].set_index(["image_id"])
        plain = table[table["condition"].isin(["clean", "cluttered"])]
        # the nothing row is edited from the cluttered row, or from row 0 for clean pictures
        source = plain[(plain["condition"] == "cluttered") | plain["version"].eq("clean")].drop_duplicates("image_id").set_index("image_id")
        gap = float(nothing["check"].max())
        same = float((nothing["answer"] == source.loc[nothing.index, "answer"]).mean())
        r.lines += [f"- largest logit gap of the nothing row against its plain row (must be {'0' if r.tolerance == 0 else f'<= {r.tolerance:g}'}): {gap:.3g}",
                    f"- nothing answers equal the plain answers: {same:.2%}"]
        r.check(f"{name}: nothing removed equals the plain row", gap <= r.tolerance and same == 1.0)
        finite_and_parsed(r, table, name)
        hook = pd.to_numeric(table["hook_gap"], errors="coerce")
        inputs = pd.to_numeric(table["input_gap"], errors="coerce")
        r.lines += [f"- edit inside the model against the editor rerun on the same notes, {int(hook.notna().sum())} rows: "
                    f"largest difference {hook.max():.3g} (must be 0)",
                    f"- saved activations against the notes inside the batch: largest {inputs.max():.3g}, median {inputs.median():.3g} "
                    "(share of the notes' size; reported)"]
        r.check(f"{name}: the edit inside the model is the editor's own output", hook.notna().any() and hook.max() == 0)
        engine(r, folder, name)
        oracle_against_ceiling(r, table, name)
        r.lines.append("")


def oracle_against_ceiling(r: Report, table: pd.DataFrame, name: str) -> None:
    """The oracle row (clean notes at the edit layer, in an 8-row batch) must equal the ceiling's cutL_all row."""
    ceiling_folder = (r.ceiling or r.results) / "ceiling" / r.model / OBJECTS.name
    oracles = sorted(c for c in table["condition"].unique() if c.startswith("oracle"))
    if not oracles or not ceiling_folder.exists():
        return
    choice = files.read_json((r.ceiling or r.results) / "layersweep" / r.model / OBJECTS.name / "choice.json")
    ceiling_rows = load_rows(ceiling_folder)
    for oracle in oracles:
        layer = int(oracle[len("oracle"):] or choice["L1"])
        top = ceiling_rows[ceiling_rows["condition"] == f"cut{layer}_all"].set_index("image_id")
        ours = table[table["condition"] == oracle].set_index("image_id")
        same = float((ours["answer"] == top.loc[ours.index, "answer"]).mean())
        largest = float((ours["logprob"] - top.loc[ours.index, "logprob"]).abs().max())
        r.lines += [f"- {oracle} answers equal the ceiling's cut{layer}_all: {same:.2%} of {len(ours)} pictures",
                    f"- {oracle} log p against the ceiling's cut{layer}_all: largest difference {largest:.3g} (must be 0)"]
        r.check(f"{name}: the hook acts at layer {layer} on the image tokens ({oracle} equals cut{layer}_all)",
                same == 1.0 and largest <= r.tolerance)


def autoencoders(r: Report) -> None:
    for folder in sorted(r.folder("sae").glob("layer*")):
        fits = sorted(folder.glob("sae_*.json"))
        if not fits:
            continue
        r.lines.append(f"## Autoencoders at {folder.name}")
        for path in fits:
            s = files.read_json(path)
            line = f"- {s['name']}: {s['epochs']} epochs on {s['train_pairs']:,} pairs, validation score {s['val_score']:.4g}, dead task slots {s['dead_task']:.1%}"
            if s["setting"]["clutter"]:
                line += (f", mean edit on clean tokens {s['clean_edit']:.4g} (quiet below {s['quiet_limit']:.4g}), "
                         f"clean tokens with a clutter slot active {s['clutter_active_clean']:.1%}")
            r.lines.append(line)
            numbers = [v for k, v in s.items() if isinstance(v, float) and not k.startswith("leak_explained")]
            r.check(f"autoencoders: {s['name']} at {folder.name} has finite validation numbers", all(math.isfinite(v) for v in numbers))
        r.lines.append("")
    choice = r.folder("sae") / "choice.json"
    if choice.exists():
        c = files.read_json(choice)
        r.lines += [f"- chosen: partitioned {c['partitioned']} ({'quiet' if c['partitioned_quiet'] else 'not quiet: the quietest was taken'}), "
                    f"plain {c['plain']}, candidate clutter slots per layer {c['candidates']}", ""]


def ranking(r: Report) -> None:
    attrib = r.folder("attrib")
    if attrib.exists():
        table = load_rows(attrib)
        finite = bool((table["finite"] == "True").all())
        gains_finite = all(math.isfinite(float(v)) for g in table["gains"] for v in g.split())
        r.lines += [f"## Ranking: attribution on {table['image_id'].nunique()} pictures",
                    f"- gradients finite (scaled or unscaled) on every picture: {finite}; every gain finite: {gains_finite}"]
        r.check("ranking: every attribution gradient and gain is finite", finite and gains_finite)
    ablate = r.folder("ablate")
    if ablate.exists() and has_rows(ablate):
        table = load_rows(ablate)
        finite = bool(pd.to_numeric(table["logprob_gain"]).map(math.isfinite).all())
        r.lines.append(f"- direct ablation: {len(table)} rows, every log p finite: {finite}")
        r.check("ranking: every direct ablation log p is finite", finite)
    if attrib.exists() or ablate.exists():
        r.lines.append("")


def crossfit(r: Report) -> None:
    folds = sorted(r.folder("test").glob("fold*/summary.json"))
    if not folds:
        return
    summaries = [files.read_json(f) for f in folds]
    tested = [set(s["test_scenes"]) for s in summaries]
    r.lines.append(f"## Cross-fit: {len(summaries)} folds at layer {summaries[0]['layer']}")
    for s in summaries:
        full = s["full_clutter_edit"]
        r.lines.append(f"- fold {s['fold']}: {len(s['train_scenes'])} training and {len(s['test_scenes'])} test scenes, "
                       f"{s['candidates']} candidate slots, full clutter edit on clean tokens {full['clean_edit']:.4g} "
                       f"({'quiet' if full['quiet'] else 'not quiet'}; reported)")
        r.check(f"cross-fit fold {s['fold']}: no editor is trained on a scene it edits", not set(s["train_scenes"]) & set(s["test_scenes"]))
        r.check(f"cross-fit fold {s['fold']}: validation scenes are neither trained on nor tested",
                not set(s["val_scenes"]) & (set(s["train_scenes"]) | set(s["test_scenes"])))
    every = set().union(*tested)
    r.check("cross-fit: every scene outside validation is tested exactly once", sum(len(t) for t in tested) == len(every))
    r.check("cross-fit: every fold has its mechanism features",
            all((f.parent / "mechanism.npz").exists() and (f.parent / "leak_left.csv").exists() for f in folds))
    attrib = r.folder("attrib_test")
    if attrib.exists() and has_rows(attrib):
        table = load_rows(attrib)
        r.check("cross-fit: every fold's attribution is finite", bool((table["finite"] == "True").all()))
    r.lines.append("")


SECTIONS: list[Callable[[Report], None]] = [run_summary, data, layersweep, ceiling, acts, editor_fit, autoencoders, ranking,
                                            crossfit, evaluations]


def main() -> None:
    parser = argparse.ArgumentParser(description="health report of one downloaded run")
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    parser.add_argument("--name", default=None, help="name of the report file")
    parser.add_argument("--tolerance", type=float, default=0.0, help="identity-check tolerance; CPU tests only")
    parser.add_argument("--part1", type=Path, default=None, help="Part 1's swap result folder for the same model")
    parser.add_argument("--ceiling", type=Path, default=None, help="the stage 1 results folder, if run in another session")
    args = parser.parse_args()
    r = Report(args.results, args.model, args.tolerance, args.part1, args.ceiling)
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
