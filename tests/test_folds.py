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


def test_uneven_folds_are_refused():
    with pytest.raises(AssertionError, match="equal folds"):
        folds.make_folds([(1, "train"), (2, "train"), (3, "test")], n_folds=2)
