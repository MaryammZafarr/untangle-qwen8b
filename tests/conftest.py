from pathlib import Path

import pytest

import synthetic
from untangle_qwen8b.settings import DatasetSpec


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, DatasetSpec]:
    """Root folder and pinned spec of a 6-scene synthetic Objects-VQA."""
    root = tmp_path_factory.mktemp("data")
    return root, synthetic.build(root)
