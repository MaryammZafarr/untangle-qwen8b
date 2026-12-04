import pytest

from untangle_qwen8b.data import dataset, scorer


@pytest.fixture(scope="module")
def official():
    return scorer.load(scorer.fetch("mirror"))


@pytest.mark.network
def test_gold_answers_score_exactly(official, synthetic_data):
    root, spec = synthetic_data
    for scene in dataset.load_scenes(spec, root):
        for picture in scene.pictures:
            # the model's text starts after the prefill, as in the real runs
            result = scorer.score(official, spec.prefill, picture.answer[len(spec.prefill):] + "\n", picture.counts)
            assert result["parsed"] and result["exact_match"], picture.image_id


@pytest.mark.network
def test_wrong_and_unparsable_answers(official):
    truth = {"apple": 1, "cat": 2, "dog": 0, "car": 1}
    wrong = scorer.score(official, "apple:", " 1, cat: 3, dog: 0, car: 1", truth)
    assert wrong["parsed"] and not wrong["exact_match"] and wrong["total_bias"] == 1
    assert not scorer.score(official, "apple:", " lots", truth)["parsed"]


@pytest.mark.network
def test_a_changed_scorer_is_refused(tmp_path):
    copy = tmp_path / "vqa_scoring.py"
    copy.write_bytes(scorer.fetch("mirror").read_bytes() + b"\n# edited\n")
    with pytest.raises(AssertionError, match="not the pinned scorer"):
        scorer.load(copy)
