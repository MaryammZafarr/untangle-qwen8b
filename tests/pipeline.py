"""Helpers for the end-to-end tests: run package modules as their own processes, as Kaggle does."""

import os
import subprocess
import sys
from pathlib import Path

from untangle_qwen8b.paths import ROOT

# identity checks must be exact on the GPU; on the CPU, float32 rounding depends on a row's place in the batch
CPU_TOLERANCE = "1e-4"


def stage_env(tmp: Path, models: Path, data: Path, **extra: str) -> dict[str, str]:
    """Environment of a CPU run on the tiny model and the first four synthetic scenes."""
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
        "UQ8_MODELS": str(models), "UQ8_DATA": str(data), "UQ8_RESULTS": str(tmp / "results"),
        "UQ8_ACTS": str(tmp / "acts"), "UQ8_ANALYSIS": str(tmp / "analysis"), "UQ8_CACHE": str(ROOT / "cache"),
        "UQ8_DTYPE": "float32", "UQ8_DEVICE_MAP": "cpu", "UQ8_FETCH": "0", "UQ8_SCORER_SOURCE": "mirror",
        "UQ8_SCENES": "4", "UQ8_CHUNK": "1", "UQ8_SWEEP_LAYERS": "1,2,3,4", "UQ8_BOOT": "200", "UQ8_CHECK_PICTURES": "2",
        "UQ8_MAX_EPOCHS": "2", "PYTHONWARNINGS": "ignore",
        **extra,
    }


def run(module: str, env: dict[str, str], *args: str) -> str:
    done = subprocess.run([sys.executable, "-X", "utf8", "-m", module, *args], env=env, capture_output=True, text=True,
                          encoding="utf-8")
    assert done.returncode == 0, f"{module} failed:\n{done.stdout[-3000:]}\n{done.stderr[-5000:]}"
    return done.stdout


def verdicts(report: str) -> dict[str, bool]:
    """The PASS/FAIL lines of a health report."""
    out = {}
    for line in report.splitlines():
        if line.startswith("- PASS: ") or line.startswith("- FAIL: "):
            out[line[8:]] = line.startswith("- PASS")
    return out
