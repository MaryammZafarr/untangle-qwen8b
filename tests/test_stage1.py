import pytest

from pipeline import run, stage_env, verdicts
from untangle_qwen8b import files
from untangle_qwen8b.analysis.stats import load_rows

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def layers_run(tiny_dir, synthetic_data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stage1")
    env = stage_env(tmp, tiny_dir.parent, synthetic_data[0])
    run("untangle_qwen8b.stages.run", env, "--mode", "layers", "--model", "tiny")
    return tmp, env


def test_the_layers_mode_completes_every_step(layers_run):
    tmp, _ = layers_run
    manifest = files.read_json(tmp / "results" / "manifest.json")
    steps = {s["step"]: s for s in manifest["steps"]}
    assert steps["layersweep"]["chunks"] == "1/1" and steps["chooselayers"]["chunks"] == "1/1"
    assert steps["ceiling"]["chunks"] == "4/4" and steps["ceiling"]["exit_codes"] == [0, 0]


def test_the_sweep_covers_validation_only_and_the_choice_follows_the_rule(layers_run):
    tmp, _ = layers_run
    folder = tmp / "results" / "layersweep" / "tiny" / "objects"
    table = load_rows(folder)
    assert set(table["split"]) == {"validation"} and table["image_id"].nunique() == 4
    assert table.groupby("image_id")["condition"].nunique().eq(10).all()
    choice = files.read_json(folder / "choice.json")
    assert choice["L1"] in (1, 2, 3, 4) and choice["L2"] in (1, 2, 3, 4) and choice["L1"] != choice["L2"]


def test_ceiling_rows_and_checks(layers_run):
    tmp, _ = layers_run
    folder = tmp / "results" / "ceiling" / "tiny" / "objects"
    table = load_rows(folder)
    choice = files.read_json(tmp / "results" / "layersweep" / "tiny" / "objects" / "choice.json")
    expected = {"clean", "cluttered", "A", "D"} | {f"cut{l}_{k}" for l in (choice["L1"], choice["L2"]) for k in ("U", "all")}
    assert set(table["condition"]) == expected and table["image_id"].nunique() == 16
    assert table.loc[table["condition"].isin(["A", "D"]), "check"].max() <= 1e-5
    # the engine check ran on the first two pictures of the run
    assert len(load_rows(folder, "engine_*.csv")) == 2


def test_analyses_and_health_report(layers_run):
    tmp, env = layers_run
    results = str(tmp / "results")
    assert "gate G1" in run("untangle_qwen8b.analysis.ceiling", env, results, "--model", "tiny")
    run("untangle_qwen8b.analysis.layers", env, results, "--model", "tiny")
    report = run("untangle_qwen8b.analysis.health", env, results, "--model", "tiny", "--tolerance", "1e-5")
    found = verdicts(report)
    # offline CPU runs cannot check the pinned dataset hashes, and a model with random weights writes answers that do
    # not parse; every other check must pass
    assert found.pop("the dataset matches the pinned hashes") is False
    found.pop("ceiling: every answer parsed")
    assert found and all(found.values()), [k for k, v in found.items() if not v]
    stats = tmp / "analysis" / "stats"
    assert (stats / "ceiling_tiny_objects.md").exists() and (stats / "layers_tiny_objects.md").exists()
