"""Cross-fit folds (RULES 9.10): a seed-0 permutation of the scenes outside validation, cut into equal folds."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from untangle_qwen8b import files, paths
from untangle_qwen8b.settings import PROTOCOL, Protocol

VALIDATION = "val"
TEAM_FOLDS = paths.REFERENCE / "team_folds.csv"
# the team's folds come from the unshrunk protocol, whatever fold count a probe or test sets through UQ8_FOLDS
TEAM_FOLD_COUNT = Protocol().folds
TEAM_FOLD_SEED = Protocol().fold_seed


def make_folds(scene_splits: Iterable[tuple[int, str]], n_folds: int = PROTOCOL.folds,
               seed: int = PROTOCOL.fold_seed) -> dict[int, int | str]:
    """Fold number of every scene outside validation, and "val" for the validation scenes."""
    splits = dict(scene_splits)
    out: dict[int, int | str] = {s: VALIDATION for s, split in splits.items() if split == "validation"}
    rest = np.array(sorted(s for s, split in splits.items() if split != "validation"))
    size = len(rest) // n_folds
    assert size * n_folds == len(rest), f"{len(rest)} scenes do not split into {n_folds} equal folds"
    order = np.random.default_rng(seed).permutation(rest)
    for i, scene in enumerate(order):
        out[int(scene)] = i // size
    return out


def read_team_folds(path: Path = TEAM_FOLDS) -> dict[int, int | str]:
    return {int(r["scene_id"]): (r["fold"] if r["fold"] == VALIDATION else int(r["fold"])) for r in files.read_csv(path)}


def equal_team_folds(scene_splits: Iterable[tuple[int, str]], path: Path = TEAM_FOLDS) -> bool:
    """Whether the full dataset's scenes give the team's folds.csv under the team's fold count and seed."""
    return make_folds(scene_splits, TEAM_FOLD_COUNT, TEAM_FOLD_SEED) == read_team_folds(path)


def check_against_team(folds: dict[int, int | str], path: Path = TEAM_FOLDS) -> None:
    """The folds must be the team's, so 4B and 8B are tested on the same scenes in the same folds."""
    team = read_team_folds(path)
    assert folds == team, f"folds differ from the team's on {sum(folds.get(s) != f for s, f in team.items())} scenes"
