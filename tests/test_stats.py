import numpy as np
import pandas as pd
import pytest

from untangle_qwen8b.analysis.layers import choose
from untangle_qwen8b.analysis.stats import Estimate, SceneSums, compare, mcnemar, ratio, wide


def test_ratio_is_a_ratio_of_sums_with_a_range_that_contains_it():
    num = np.array([1.0, 2.0, 3.0, 4.0])
    den = np.array([2.0, 2.0, 2.0, 2.0])
    resamples = np.random.default_rng(0).integers(0, 4, size=(2000, 4))
    e = ratio(num, den, resamples)
    assert e.value == pytest.approx(10 / 8)
    assert e.low <= e.value <= e.high and e.low >= 0.5 and e.high <= 2.0


def test_scene_sums_resample_whole_scenes():
    # two pictures in scene 7, one in scene 9: the sums are per scene
    sums = SceneSums(np.array([7, 7, 9]), boot=50)
    assert sums(np.array([1.0, 2.0, 5.0])).tolist() == [3.0, 5.0]
    assert sums.resamples.shape == (50, 2)


def test_wide_has_one_row_per_picture_and_keeps_score_only_conditions():
    rows = []
    for scene, split in [(1, "train"), (2, "test")]:
        for version in ["lookalikes", "everything"]:
            for condition, correct in [("cluttered", 0.0), ("edit", 1.0), ("cut4_all", np.nan)]:
                rows.append({"scene_id": scene, "image_id": f"obj_{scene}_{version}", "version": version, "split": split,
                             "condition": condition, "exact_match": correct, "logprob": -float(scene)})
    table = wide(pd.DataFrame(rows))
    assert len(table) == 4 and set(table["image_id"]) == {"obj_1_lookalikes", "obj_1_everything", "obj_2_lookalikes", "obj_2_everything"}
    assert {"cluttered", "edit", "cut4_all", "cluttered_lp", "edit_lp", "cut4_all_lp"} <= set(table.columns)
    assert table["cut4_all"].isna().all() and table["edit"].eq(1).all() and table["cut4_all_lp"].notna().all()


def test_mcnemar_exact():
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(10, 0) == pytest.approx(2 * 0.5 ** 10)


def test_compare_on_a_known_table():
    frame = pd.DataFrame({
        "scene_id": [1, 1, 2, 2], "A": [0.0, 0.0, 1.0, 0.0], "edit": [1.0, 0.0, 1.0, 1.0], "clean": [1.0, 1.0, 1.0, 1.0],
        "A_lp": [-3.0, -3.0, -1.0, -2.0], "edit_lp": [-1.0, -3.0, -1.0, -1.0], "clean_lp": [0.0, 0.0, 0.0, 0.0],
    })
    row = compare(frame, ["edit"], "A", top="clean")[0]
    assert row.accuracy.value == pytest.approx(0.75)
    assert row.minus_base.value == pytest.approx(0.5)
    assert row.logp_minus_base.value == pytest.approx(3.0 / 4)
    # A gets 1 of 4 right, clean 4 of 4, the edit 3 of 4: two thirds of the gap
    assert row.share.value == pytest.approx(2 / 3)
    assert row.mcnemar_p == pytest.approx(0.5)


def shares(**by_layer) -> dict[int, Estimate]:
    return {int(k[1:]): Estimate(*v) for k, v in by_layer.items()}


def test_layer_rule_takes_the_deepest_qualifying_layer_and_the_next_deeper():
    found = shares(L4=(1.0, 0.97, 1.02), L8=(0.99, 0.95, 1.01), L16=(0.96, 0.91, 1.0), L20=(0.6, 0.5, 0.7), L24=(0.3, 0.2, 0.4))
    assert choose(found) == {"L1": 16, "L2": 20, "qualified": True, "qualifying_layers": [4, 8, 16], "floor": 0.9}


def test_layer_rule_when_the_deepest_layer_qualifies():
    found = shares(L20=(0.99, 0.95, 1.0), L28=(0.98, 0.92, 1.0))
    assert (choose(found)["L1"], choose(found)["L2"]) == (28, 20)


def test_layer_rule_when_no_layer_qualifies():
    found = shares(L4=(0.7, 0.6, 0.8), L8=(0.85, 0.8, 0.89), L12=(0.5, 0.4, 0.6))
    result = choose(found)
    assert (result["L1"], result["L2"], result["qualified"]) == (8, 12, False)
