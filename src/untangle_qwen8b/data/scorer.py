"""The dataset's official scorer (vqa_scoring.py), pinned by its sha256.

Accuracy is exact match as this file defines it (RULES section 2), so it is loaded rather than rewritten.
On Kaggle it comes from the public team repo at the pinned commit (scripts/vqa_scoring.py, the copy the team scores
with). The Hugging Face copy is an older upload (sha256 01eeddaf...) that lacks the later Lines-VQA additions; its
counting code is the same, but its bytes are not the pinned ones, so the check refuses it.
"""

import hashlib
import importlib.util
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Literal

from untangle_qwen8b import paths
from untangle_qwen8b.settings import OBJECTS, SCORER, DatasetSpec, ScorerSpec

Source = Literal["hf", "mirror"]


def fetch(source: Source, dest: Path | None = None, token: str | None = None,
          spec: ScorerSpec = SCORER, dataset: DatasetSpec = OBJECTS) -> Path:
    """Download the scorer once and return its local path."""
    dest = dest or paths.CACHE / "scorer" / source / "vqa_scoring.py"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source == "hf":
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(dataset.hf_repo, spec.hf_filename, repo_type="dataset",
                                         revision=dataset.hf_revision, token=token, cache_dir=str(paths.CACHE / "hf"))
            dest.write_bytes(Path(downloaded).read_bytes())
        else:
            with urllib.request.urlopen(spec.mirror_url, timeout=60) as response:
                dest.write_bytes(response.read())
    return dest


def load(path: Path, spec: ScorerSpec = SCORER) -> ModuleType:
    """Import the scorer from a file after checking that its bytes are the pinned ones."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == spec.sha256, f"{path} is not the pinned scorer (sha256 {digest})"
    module_spec = importlib.util.spec_from_file_location("vqa_scoring", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def score(scorer: ModuleType, prefill: str, generated: str, truth: dict[str, int]) -> dict:
    """Score one answer the way Study 3 and Part 1 did: the prefill plus the generated text, trailing space removed."""
    return scorer.score_answer(prefill + generated.rstrip(), truth)
