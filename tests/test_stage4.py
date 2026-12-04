import pytest

from pipeline import CPU_TOLERANCE, run, stage_env, verdicts
from untangle_qwen8b import files
from untangle_qwen8b.analysis.stats import load_rows

pytestmark = pytest.mark.network


def test_every_fold_is_fitted_with_clean_splits(test_run):
    base = test_run.results / "test" / "tiny" / "objects"
    summaries = [files.read_json(base / f"fold{f}" / "summary.json") for f in range(3)]
    tested = [s for summary in summaries for s in summary["test_scenes"]]
    assert sorted(tested) == [1, 2, 4]
    for s in summaries:
        assert not set(s["train_scenes"]) & set(s["test_scenes"]) and 3 not in s["train_scenes"] + s["test_scenes"]
        for name in ["sae.pt", "plain.pt", "lin_a.pt", "lin_b.pt", "mlp.pt", "rank.csv", "mechanism.npz", "leak_left.csv"]:
            assert (base / f"fold{s['fold']}" / name).exists(), name


def test_test_rows(test_run):
    table = load_rows(test_run.results / "eval_test" / "tiny" / "objects")
    assert set(table["split"]) == {"train", "test"} and table["scene_id"].nunique() == 3
    cluttered = table[table["version"] != "clean"]
    assert set(cluttered["condition"]) == {"clean", "cluttered", "nothing", "sae", "sae_random", "sae_random_slots", "lin_a",
                                           "lin_b", "plain_sae", "mlp", "sae_untouched"}
    assert "sae_untouched" not in set(table[table["version"] == "clean"]["condition"])


def test_test_analysis_health_and_comparison(test_run):
    env, results = test_run.env, str(test_run.results)
    printed = run("untangle_qwen8b.analysis.test", env, results, "--model", "tiny")
    assert "gap closed" in printed
    report = (test_run.tmp / "analysis" / "stats" / "test_tiny_objects.md").read_text(encoding="utf-8")
    for section in ["Primary test", "Required comparison", "Reading", "Probe 2", "Over- and under-counting"]:
        assert section in report
    # the statistics count real pictures only: 3 scenes x 4 cluttered versions, 3 clean pictures
    stats = files.read_csv(test_run.tmp / "analysis" / "stats" / "test_tiny_objects.csv")
    pooled = [r for r in stats if r["run"] == "sae" and r["version"] == "pooled" and r["group"] == "outside validation"]
    assert [int(r["pictures"]) for r in pooled] == [12]
    assert [int(r["pictures"]) for r in stats if r["run"] == "sae" and r["version"] == "clean"] == [3]
    found = verdicts(run("untangle_qwen8b.analysis.health", env, results, "--model", "tiny", "--tolerance", CPU_TOLERANCE))
    assert found.pop("the dataset matches the pinned hashes") is False
    for unparsable in [k for k in found if k.endswith("every answer parsed")]:
        found.pop(unparsable)
    assert all(found.values()), [k for k, v in found.items() if not v]
    assert "cross-fit: every scene outside validation is tested exactly once" in found
    headline = str(test_run.tmp / "analysis" / "stats" / "test_headline_tiny.csv")
    rows = str(test_run.results / "eval_test" / "tiny" / "objects")
    compared = run("untangle_qwen8b.analysis.compare", env, "--ours", headline, "--team", headline, "--ours-rows", rows, "--team-rows", rows)
    # a random-weight model answers nothing right, so its gap closed is undefined (0 / 0); the values are unit-tested
    assert "Paired over the shared scenes: gap closed, 8B minus 4B" in compared and "Context from Part 1" in compared


def test_the_probe_mode_chains_every_stage(tiny_dir, synthetic_data, tmp_path):
    env = stage_env(tmp_path, tiny_dir.parent, synthetic_data[0], UQ8_FOLDS="3", UQ8_ANALYSIS=str(tmp_path / "results" / "analysis"),
                    UQ8_FROZEN=str(tmp_path / "results" / "analysis" / "stats" / "frozen_proposal_tiny.json"))
    run("untangle_qwen8b.stages.run", env, "--mode", "probe", "--model", "tiny")
    manifest = files.read_json(tmp_path / "results" / "manifest.json")
    steps = [s for s in manifest["steps"] if not s["step"].startswith("fetch")]
    assert [s["step"] for s in steps][-1] == "eval_test"
    assert all(s["chunks"].split("/")[0] == s["chunks"].split("/")[1] for s in steps), steps
