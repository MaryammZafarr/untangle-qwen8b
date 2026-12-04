"""Folder roots. Kaggle and the tests point them elsewhere through environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _from_env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default)))


DATA = _from_env("UQ8_DATA", ROOT / "data")
RESULTS = _from_env("UQ8_RESULTS", ROOT / "runs" / "local")
MODELS = _from_env("UQ8_MODELS", ROOT / "cache" / "models")
CACHE = _from_env("UQ8_CACHE", ROOT / "cache")
# activations are large, so Kaggle keeps them outside the results that get downloaded
ACTS = _from_env("UQ8_ACTS", RESULTS / "acts")
ANALYSIS = _from_env("UQ8_ANALYSIS", ROOT / "analysis")
REFERENCE = ROOT / "reference"
