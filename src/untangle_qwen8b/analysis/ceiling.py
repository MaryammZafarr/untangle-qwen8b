"""Stage 1b tables and gate G1 (RULES section 6).

G1 passes if, on the validation scenes, cutL1_all beats A in accuracy as a point estimate AND the 95% range of its
log p gain over A is above 0. A is the plain cluttered picture (the A row equals it exactly, a health check).
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from untangle_qwen8b import files, paths
from untangle_qwen8b.analysis.stats import compare, flat, load_rows, markdown, wide
from untangle_qwen8b.settings import MODELS, OBJECTS

GROUPS = [("all scenes", None), ("outside validation", "outside"), ("test split", "test"), ("validation", "validation")]


def select(frame: pd.DataFrame, group: str | None) -> pd.DataFrame:
    if group is None:
        return frame
    if group == "outside":
        return frame[frame["split"] != "validation"]
    return frame[frame["split"] == group]


def gate(frame: pd.DataFrame, layer: int) -> dict:
    """G1 on the validation pictures, pooled over versions."""
    row = compare(select(frame, "validation"), [f"cut{layer}_all"], "cluttered", top="clean")[0]
    passed = row.minus_base.value > 0 and row.logp_minus_base.low > 0
    return {"layer": layer, "accuracy_gain": row.minus_base, "logp_gain": row.logp_minus_base, "pass": passed}


def main() -> None:
    parser = argparse.ArgumentParser(description="ceiling tables and gate G1")
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    args = parser.parse_args()
    table = load_rows(args.results / "ceiling" / args.model / OBJECTS.name)
    choice = files.read_json(args.results / "layersweep" / args.model / OBJECTS.name / "choice.json")
    frame = wide(table)
    runs = ["A", "D"] + sorted({c for c in table["condition"] if re.match(r"^cut\d+_", c)}, key=lambda c: (int(c[3:].split("_")[0]), c))
    g1 = gate(frame, choice["L1"])
    verdict = "pass" if g1["pass"] else "fail"
    lines = [f"# Ceiling of a one-layer edit (stage 1b): {args.model} on {OBJECTS.name}", "",
             f"{len(frame)} cluttered pictures from {frame['scene_id'].nunique()} scenes. Each `cutL` row gives clean notes "
             "at decoder layer L only: `_U` to the untouched squares, `_all` to all 256 image tokens. A is the plain "
             "cluttered picture and clean the plain clean one; share = (row − A) / (clean − A). Ranges: 95%, scene resamples.", "",
             "## Gate G1 (RULES section 6, fixed before any data)", "",
             f"`cut{g1['layer']}_all` against A on the validation scenes: accuracy {g1['accuracy_gain'].fmt()} points "
             f"(point estimate must be above 0), log p {g1['logp_gain'].fmt(1, 2)} nats (range must be above 0) -> **{verdict}**", ""]
    records = []
    for name, group in GROUPS:
        part = select(frame, group)
        if part.empty:
            continue
        lines += [f"## {name} ({part['scene_id'].nunique()} scenes)", ""]
        for version in ["pooled"] + list(OBJECTS.versions[1:]):
            subset = part if version == "pooled" else part[part["version"] == version]
            if subset.empty:
                continue
            result = compare(subset, ["clean"] + runs, "cluttered", top="clean")
            lines += [f"### {version}", ""] + markdown(result, "A") + [""]
            records += flat(result, group=name, version=version)
    out = paths.ANALYSIS / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ceiling_{args.model}_{OBJECTS.name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    files.write_csv(out / f"ceiling_{args.model}_{OBJECTS.name}.csv", records)
    print(f"ceiling {args.model}: {len(frame)} pictures, gate G1 at layer {g1['layer']}: {verdict}")


if __name__ == "__main__":
    main()
