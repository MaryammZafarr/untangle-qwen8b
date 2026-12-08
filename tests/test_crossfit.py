import numpy as np
import pandas as pd
import pytest
import torch

from untangle_qwen8b.analysis.compare import paired_gap_difference
from untangle_qwen8b.analysis.stats import Estimate
from untangle_qwen8b.analysis.test import outcome
from untangle_qwen8b.data.folds import VALIDATION
from untangle_qwen8b.editors.base import Oracle, OnSquares
from untangle_qwen8b.stages.crossfit import fold_scenes, parse
from untangle_qwen8b.stages.evaluate import plain_selection

UP, ZERO, DOWN = Estimate(0.3, 0.1, 0.5), Estimate(0.0, -0.1, 0.1), Estimate(-0.3, -0.5, -0.1)


def test_fold_scenes_keep_training_test_and_validation_apart():
    folds = {1: 0, 2: 1, 3: VALIDATION, 4: 2, 5: 0, 6: VALIDATION}
    train, test, val = fold_scenes(folds, 0)
    assert (train, test, val) == ([2, 4], [1, 5], [3, 6])


def test_parse_reads_the_frozen_setting_strings():
    assert parse("rank=16 strength=0.1") == {"rank": 16.0, "strength": 0.1}
    assert parse("k=4") == {"k": 4.0}


@pytest.mark.parametrize("gap, random, linear, ceiling, starts", [
    (UP, UP, [UP, UP], UP, "Gap closed above 0, beats the random edit, beats the linear"),
    (UP, UP, [UP, ZERO], UP, "Gap closed above 0, beats the random edit, about equal"),
    (UP, ZERO, [UP, UP], UP, "Gap closed above 0, does not beat"),
    (ZERO, UP, [UP, UP], UP, "Gap closed not above 0, ceiling clearly above A"),
    (DOWN, DOWN, [DOWN, DOWN], ZERO, "Ceiling not above A"),
])
def test_the_outcome_table_of_rules_section_5(gap, random, linear, ceiling, starts):
    assert outcome(gap, random, linear, ceiling).startswith(starts)


def frame(sae: list[float]) -> pd.DataFrame:
    """Four scenes with two pictures each: A gets nothing right, the clean picture everything."""
    return pd.DataFrame({"scene_id": np.repeat([1, 2, 3, 4], 2), "cluttered": 0.0, "clean": 1.0, "sae": sae})


def test_paired_gap_difference_is_exactly_zero_for_a_run_against_itself():
    ours = frame([1, 0, 1, 1, 0, 0, 1, 0])
    same = paired_gap_difference(ours, ours.copy())
    assert (same.value, same.low, same.high) == (0.0, 0.0, 0.0)


def test_paired_gap_difference_on_known_runs():
    # 8B closes 4 of 8 gaps, 4B closes 2 of 8
    diff = paired_gap_difference(frame([1, 1, 1, 1, 0, 0, 0, 0]), frame([1, 0, 1, 0, 0, 0, 0, 0]))
    assert diff.value == pytest.approx(0.25) and diff.low <= 0.25 <= diff.high


def test_plain_selection_takes_top_k_or_as_many_as_the_clutter_block_for_all():
    order = [(7, 0.9), (2, 0.5), (11, 0.1), (4, -0.2), (5, -0.4)]
    assert plain_selection(order, 2, clutter_size=3) == [7, 2]
    # "all": the same number as the partitioned SAE's clutter slots, best gaps first, positive or not
    assert plain_selection(order, "all", clutter_size=4) == [7, 2, 11, 4]


def test_untouched_only_edit_leaves_the_other_squares_alone():
    notes, clean = torch.zeros(256, 3), torch.ones(256, 3)
    squares = np.zeros(256, bool)
    squares[:10] = True
    out = OnSquares(Oracle(), squares)(notes, clean)
    assert out[:10].eq(1).all() and out[10:].eq(0).all()
