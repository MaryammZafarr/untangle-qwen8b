import pytest

from pipeline import CPU_TOLERANCE, run, verdicts
from untangle_qwen8b import files
from untangle_qwen8b.analysis.stats import load_rows
from untangle_qwen8b.settings import PROTOCOL

pytestmark = pytest.mark.network


def test_grid_choice_and_ranking_files(sae_run):
    base = sae_run.results / "sae" / "tiny" / "objects"
    layers = files.read_json(sae_run.results / "layersweep" / "tiny" / "objects" / "choice.json")
    assert len(list((base / f"layer{layers['L1']}").glob("sae_*.json"))) == 8
    choice = files.read_json(base / "choice.json")
    assert choice["partitioned"].startswith("part") and choice["plain"].startswith("plain")
    for layer in (layers["L1"], layers["L2"]):
        folder = base / f"layer{layer}"
        assert (folder / "sae.pt").exists() and (folder / "activity.csv").exists()
        ranked = [r for r in files.read_csv(folder / "rank.csv") if r["rank"] != ""]
        assert [int(r["rank"]) for r in ranked] == list(range(1, len(ranked) + 1))
        assert all(float(a["gain"]) >= float(b["gain"]) for a, b in zip(ranked, ranked[1:]))
    assert (base / f"layer{layers['L1']}" / "plain_rank.csv").exists()


def test_sweep_rows(sae_run):
    table = load_rows(sae_run.results / "eval_sweep" / "tiny" / "objects")
    layers = files.read_json(sae_run.results / "layersweep" / "tiny" / "objects" / "choice.json")
    sweep = {c for c in table["condition"] if c.startswith("sae")}
    assert len(sweep) == 2 * len(PROTOCOL.sweep_k) * len(PROTOCOL.sweep_alpha)
    cluttered = table[table["version"] != "clean"]
    # every cluttered picture: plain rows once, nothing, both oracles and every sweep row
    assert cluttered.groupby("image_id").size().eq(2 + 1 + 2 + len(sweep)).all()
    assert {f"oracle{layers['L1']}", f"oracle{layers['L2']}"} <= set(cluttered["condition"])


def test_stage3_analyses_and_health_report(sae_run):
    env, results = sae_run.env, str(sae_run.results)
    printed = run("untangle_qwen8b.analysis.select", env, results, "--model", "tiny")
    assert "chosen sae" in printed
    proposal = files.read_json(sae_run.tmp / "analysis" / "stats" / "frozen_proposal_tiny.json")
    assert {"layer", "k", "alpha", "partitioned", "plain", "lin_a", "lin_b", "mlp_epochs"} <= set(proposal)
    found = verdicts(run("untangle_qwen8b.analysis.health", env, results, "--model", "tiny", "--tolerance", CPU_TOLERANCE))
    assert found.pop("the dataset matches the pinned hashes") is False
    for unparsable in [k for k in found if k.endswith("every answer parsed")]:
        found.pop(unparsable)
    assert all(found.values()), [k for k, v in found.items() if not v]
    assert any(k.startswith("eval_sweep: the hook acts at layer") for k in found)
