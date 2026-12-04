import numpy as np
import pytest

from pipeline import CPU_TOLERANCE, run, verdicts
from untangle_qwen8b import files
from untangle_qwen8b.analysis.stats import load_rows

pytestmark = pytest.mark.network


def test_activations_cover_every_scene_and_version(editors_run):
    acts = sorted((editors_run.tmp / "acts" / "tiny" / "objects").glob("scene_*.npz"))
    assert len(acts) == 4
    choice = files.read_json(editors_run.results / "layersweep" / "tiny" / "objects" / "choice.json")
    with np.load(acts[0]) as saved:
        for layer in {choice["L1"], choice["L2"]}:
            assert saved[f"h{layer}"].shape == (5, 256, 64) and saved[f"h{layer}"].dtype == np.float16
        assert saved["types"].shape == (5, 256)


def test_editors_are_fitted_and_chosen_on_validation(editors_run):
    summary = files.read_json(editors_run.results / "editors" / "tiny" / "objects" / "summary.json")
    assert set(summary["chosen"]) == {"lin_a", "lin_b", "mlp"}
    assert summary["train_scenes"] == 2 and summary["val_scenes"] == 1
    layer = summary["layer"]
    for family in ["lin_a", "lin_b", "mlp"]:
        assert (editors_run.results / "editors" / "tiny" / "objects" / f"layer{layer}" / f"{family}.pt").exists()


def test_evaluation_rows_and_exact_hook_check(editors_run):
    table = load_rows(editors_run.results / "eval_editors" / "tiny" / "objects")
    cluttered = table[table["version"] != "clean"]
    clean = table[table["version"] == "clean"]
    assert set(cluttered["condition"]) == {"clean", "cluttered", "nothing", "oracle", "lin_a", "lin_b", "mlp", "mlp_random"}
    assert set(clean["condition"]) == {"clean", "nothing", "lin_a", "lin_b", "mlp"}
    hook = table["hook_gap"].replace("", np.nan).astype(float)
    assert hook.notna().any() and hook.max() == 0


def test_stage2_analyses_and_health_report(editors_run):
    env, results = editors_run.env, str(editors_run.results)
    assert "gate G2" in run("untangle_qwen8b.analysis.editors", env, results, "--model", "tiny")
    found = verdicts(run("untangle_qwen8b.analysis.health", env, results, "--model", "tiny", "--tolerance", CPU_TOLERANCE))
    assert found.pop("the dataset matches the pinned hashes") is False
    for unparsable in ["ceiling: every answer parsed", "eval_editors: every answer parsed"]:
        found.pop(unparsable)
    assert all(found.values()), [k for k, v in found.items() if not v]
    assert any("oracle equals cut" in k for k in found), "the oracle must be checked against the ceiling"


def test_bridge_verdict_lists_every_pre_registered_criterion(editors_run):
    report = run("untangle_qwen8b.analysis.bridge", editors_run.env, str(editors_run.results), "--model", "tiny")
    criteria = verdicts(report)
    # a random tiny model on one validation scene cannot match the team's 4B numbers; every criterion must be judged
    assert len(criteria) == 3 + 2 + 3
    assert "mlp gain inside the team's range" in criteria and "lin_b chose the team's setting" in criteria
