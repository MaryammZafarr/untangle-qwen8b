import os
import subprocess
import sys

import pytest

from untangle_qwen8b import files
from untangle_qwen8b.data import folds


def team_splits() -> list[tuple[int, str]]:
    return [(int(r["scene_id"]), r["split"]) for r in files.read_csv(folds.TEAM_FOLDS)]


def test_the_rule_reproduces_the_team_folds_exactly():
    made = folds.make_folds(team_splits())
    folds.check_against_team(made)
    sizes = [sum(1 for f in made.values() if f == k) for k in range(5)]
    assert sizes == [85] * 5 and sum(1 for f in made.values() if f == folds.VALIDATION) == 75


def test_a_different_seed_is_caught():
    with pytest.raises(AssertionError, match="folds differ"):
        folds.check_against_team(folds.make_folds(team_splits(), seed=1))


def test_the_team_check_ignores_a_probe_fold_count():
    # the probe sets UQ8_FOLDS=3 for its four scenes; the data check still runs on all 500 with the team's five folds
    code = ("from untangle_qwen8b import files; from untangle_qwen8b.data import folds; "
            "from untangle_qwen8b.settings import PROTOCOL; assert PROTOCOL.folds == 3; "
            "assert folds.equal_team_folds((int(r['scene_id']), r['split']) for r in files.read_csv(folds.TEAM_FOLDS))")
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "UQ8_FOLDS": "3"}, check=True)


def test_uneven_folds_are_refused():
    with pytest.raises(AssertionError, match="equal folds"):
        folds.make_folds([(1, "train"), (2, "train"), (3, "test")], n_folds=2)
