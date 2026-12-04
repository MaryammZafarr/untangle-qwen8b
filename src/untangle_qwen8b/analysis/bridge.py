"""The bridge verdict (README note 5): does this implementation's stage 2 on Qwen3-VL-4B reproduce the team's?

Same model, same layer (16), same scenes, different code. If it matches, differences between the 8B and 4B results
come from the model, not from the implementation. If any criterion fails, no 8B result is read until the cause is
found and logged.
"""

import argparse
from pathlib import Path

import pandas as pd

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.editors import results_tables
from untangle_qwen8b.analysis.stats import compare
from untangle_qwen8b.settings import BRIDGE, OBJECTS

MODEL = "qwen4b"


def counts(cluttered: pd.DataFrame, clean: pd.DataFrame) -> dict[str, tuple[int, int]]:
    return {"clean": (int(clean["clean"].sum()), len(clean)), "nothing": (int(cluttered["cluttered"].sum()), len(cluttered)),
            "oracle": (int(cluttered["oracle"].sum()), len(cluttered))}


def team_agreement(results: Path, team: Path, model: str = MODEL) -> dict[str, float]:
    """Share of pictures whose answer equals the team's, per plain or oracle row (when their CSVs are given)."""
    ours = pd.concat([pd.DataFrame(files.read_csv(f)) for f in sorted((results / "eval_editors" / model / OBJECTS.name).glob("chunk_*.csv"))])
    theirs = pd.concat([pd.DataFrame(files.read_csv(f)) for f in sorted(team.glob("chunk_*.csv"))])
    out = {}
    for condition in ["clean", "cluttered", "oracle"]:
        a = ours[ours["condition"] == condition].drop_duplicates("image_id").set_index("image_id")["answer"]
        b = theirs[theirs["condition"] == condition].drop_duplicates("image_id").set_index("image_id")["answer"]
        shared = a.index.intersection(b.index)
        out[condition] = float((a[shared] == b[shared]).mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="the bridge verdict against the team's stage 2 on 4B")
    parser.add_argument("results", type=Path)
    parser.add_argument("--team", type=Path, default=None, help="the team's eval/editors result folder, if shared")
    parser.add_argument("--model", default=MODEL, help="the CPU tests run it on the tiny model")
    args = parser.parse_args()
    cluttered, clean = results_tables(args.results, args.model)
    summary = files.read_json(args.results / "editors" / args.model / OBJECTS.name / "summary.json")
    verdicts: list[tuple[str, bool]] = []
    lines = ["# Bridge run: this implementation's stage 2 on Qwen3-VL-4B against the team's", "",
             f"{len(cluttered)} cluttered and {len(clean)} clean validation pictures, layer {summary['layer']}. "
             "Criteria fixed in README note 5 before the run.", ""]
    if args.team is not None:
        agreement = team_agreement(args.results, args.team, args.model)
        for condition, share in agreement.items():
            lines.append(f"- {condition}: answers equal the team's on {share:.2%} of pictures")
            verdicts.append((f"{condition} answers match the team's on at least {BRIDGE.answer_agreement:.0%}", share >= BRIDGE.answer_agreement))
    else:
        found = counts(cluttered, clean)
        for name, team_right, team_total in BRIDGE.team_correct:
            right, total = found[name]
            lines.append(f"- {name}: {right}/{total} right against the team's {team_right}/{team_total}")
            verdicts.append((f"{name} within {BRIDGE.picture_slack} pictures of the team", total == team_total and abs(right - team_right) <= BRIDGE.picture_slack))
    for family, setting in BRIDGE.team_settings:
        ours = summary["chosen"][family]["setting"]
        lines.append(f"- {family}: chosen setting {ours!r} (team {setting!r})")
        verdicts.append((f"{family} chose the team's setting", ours == setting))
    rows = {r.run: r for r in compare(cluttered, ["lin_a", "lin_b", "mlp", "mlp_random"], "cluttered", top="clean")}
    for family, low, high in BRIDGE.team_ranges:
        gain = 100 * rows[family].minus_base.value
        lines.append(f"- {family}: gain over A {gain:+.1f} points (team's 95% range [{low}, {high}])")
        verdicts.append((f"{family} gain inside the team's range", low <= gain <= high))
    lines.append(f"- mlp_random: gain over A {100 * rows['mlp_random'].minus_base.value:+.1f} points (reported, not judged)")
    passed = all(ok for _, ok in verdicts)
    lines += ["", "## Verdict", ""] + [f"- {'PASS' if ok else 'FAIL'}: {what}" for what, ok in verdicts]
    lines += ["", f"**{'The bridge holds.' if passed else 'The bridge fails: read no 8B result until the cause is found and logged.'}**", ""]
    out = paths.ANALYSIS / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"bridge_{args.model}_{OBJECTS.name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
