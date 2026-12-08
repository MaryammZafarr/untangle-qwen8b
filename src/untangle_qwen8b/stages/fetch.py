"""Fetch and check the dataset, or fetch a model, before any stage runs.

For the data it records in results/data.json: where it came from (the Hugging Face commit, or the team's generator
when UQ8_DATA_SOURCE=build), whether the pinned hashes matched, whether every gold answer scores as exact under the
official scorer, and whether the folds equal the team's.
`--offline` uses what is already on disk (the CPU tests); the health report then flags the hashes as not checked.
"""

import argparse
import os

from untangle_qwen8b import files, paths
from untangle_qwen8b.data import dataset, folds, scorer
from untangle_qwen8b.model import load
from untangle_qwen8b.settings import MODELS, OBJECTS, SCORER

FULL_SCENES = 500


def fetch_data(offline: bool) -> dict:
    token = os.environ.get("HF_TOKEN")
    scorer_source = os.environ.get("UQ8_SCORER_SOURCE", "mirror")
    if offline:
        source = None
    elif os.environ.get("UQ8_DATA_SOURCE", "hf") == "build":
        source = dataset.build(OBJECTS)
    else:
        source = f"Hugging Face commit {dataset.download(OBJECTS, token=token)}"
    scenes = dataset.load_scenes(OBJECTS)
    official = scorer.load(scorer.fetch(scorer_source, token=token))
    pictures = [p for s in scenes for p in s.pictures]
    exact = sum(official.score_answer(p.answer, p.counts)["exact_match"] for p in pictures)
    assert exact == len(pictures), f"only {exact} of {len(pictures)} gold answers score as exact"
    same_folds = None
    if len(scenes) == FULL_SCENES:
        made = folds.make_folds((s.scene_id, s.split) for s in scenes)
        same_folds = made == folds.read_team_folds()
        assert same_folds, "the cross-fit folds differ from the team's folds.csv"
    return {"source": source, "hashes": "not checked (offline)" if offline else "verified", "scenes": len(scenes),
            "pictures": len(pictures), "gold_exact": exact / len(pictures), "folds_equal_team": same_folds,
            "scorer_sha256": SCORER.sha256, "scorer_source": SCORER.mirror_url if scorer_source == "mirror" else "Hugging Face"}


def main() -> None:
    parser = argparse.ArgumentParser(description="fetch and check the data or one model")
    parser.add_argument("what", help="data, or a model name")
    parser.add_argument("--offline", action="store_true", help="check what is on disk without downloading")
    args = parser.parse_args()
    if args.what == "data":
        found = fetch_data(args.offline)
        files.write_json(paths.RESULTS / "data.json", found)
        print(f"data: {found['pictures']} pictures, hashes {found['hashes']}, gold exact {found['gold_exact']:.0%}, "
              f"folds equal the team's: {found['folds_equal_team']}")
        return
    spec = MODELS[args.what]
    if not args.offline:
        load.download(spec)
    print(f"{spec.name}: {spec.repo} at {spec.revision[:10]} in {paths.MODELS / spec.name}")


if __name__ == "__main__":
    main()
