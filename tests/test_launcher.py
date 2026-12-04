import ast

from untangle_qwen8b.paths import ROOT
from untangle_qwen8b.settings import MODELS
from untangle_qwen8b.stages.run import MODES


def launcher_modes() -> dict[str, str]:
    """The launcher's mode -> model table, read without running it (it imports Kaggle's secrets module)."""
    tree = ast.parse((ROOT / "kaggle" / "run.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "MODES":
            return {k.value: v.elts[0].value for k, v in zip(node.value.keys, node.value.values)}
    raise AssertionError("no MODES in kaggle/run.py")


def test_every_launcher_mode_exists_and_names_a_pinned_model():
    modes = launcher_modes()
    assert set(modes) == set(MODES)
    assert all(model in MODELS and model != "tiny" for model in modes.values())
    assert modes["bridge4b"] == "qwen4b" and modes["probe"] == "qwen8b"
