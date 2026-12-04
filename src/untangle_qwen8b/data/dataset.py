"""Objects-VQA: download from Hugging Face, check against the pinned hashes, and read scenes and pictures.

Every scene is drawn in five versions that differ only in their distractors; the clean version comes first.
"""

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from untangle_qwen8b import files, paths
from untangle_qwen8b.settings import OBJECTS, DatasetSpec


@dataclass(frozen=True)
class Picture:
    """One row of metadata.csv: one version of one scene."""

    image_id: str
    file_name: str
    scene_id: int
    version: str
    difficulty: int
    split: str
    question: str
    answer: str
    counts: dict[str, int]
    objects: list[dict[str, Any]]

    @property
    def targets(self) -> list[dict[str, Any]]:
        return [o for o in self.objects if o["role"] == "target"]


@dataclass(frozen=True)
class Scene:
    scene_id: int
    split: str
    pictures: tuple[Picture, ...]

    @property
    def clean(self) -> Picture:
        return self.pictures[0]

    @property
    def cluttered(self) -> tuple[Picture, ...]:
        return self.pictures[1:]


def folder(spec: DatasetSpec = OBJECTS, root: Path | None = None) -> Path:
    return (root or paths.DATA) / spec.folder


def hashes(spec: DatasetSpec = OBJECTS, root: Path | None = None) -> tuple[str, str]:
    """md5 of metadata.csv and sha256 of every image's bytes in metadata order."""
    base = folder(spec, root)
    metadata = (base / "metadata.csv").read_bytes()
    images = hashlib.sha256()
    for row in files.read_csv(base / "metadata.csv"):
        images.update((base / row["file_name"]).read_bytes())
    return hashlib.md5(metadata).hexdigest(), images.hexdigest()


def verify(spec: DatasetSpec = OBJECTS, root: Path | None = None) -> None:
    md5, sha256 = hashes(spec, root)
    assert md5 == spec.metadata_md5, f"{spec.name}: metadata.csv differs from the pinned build ({md5})"
    assert sha256 == spec.images_sha256, f"{spec.name}: image bytes differ from the pinned build ({sha256})"


def download(spec: DatasetSpec = OBJECTS, root: Path | None = None, token: str | None = None) -> str:
    """Fetch and unpack the dataset archive, check it, and return the Hugging Face commit it came from."""
    from huggingface_hub import HfApi, hf_hub_download

    commit = HfApi(token=token).dataset_info(spec.hf_repo, revision=spec.hf_revision).sha
    archive = hf_hub_download(spec.hf_repo, spec.archive, repo_type="dataset", revision=commit, token=token,
                              cache_dir=str(paths.CACHE / "hf"))
    target = root or paths.DATA
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)
    verify(spec, target)
    return commit


def _picture(row: dict[str, str], spec: DatasetSpec) -> Picture:
    return Picture(
        image_id=row["image_id"],
        file_name=row["file_name"],
        scene_id=int(row["scene_id"]),
        version=row["version"],
        difficulty=int(row["difficulty"]),
        split=row["split"],
        question=row["question"],
        answer=row["answer"],
        counts={c: int(row[f"count_{c}"]) for c in spec.classes},
        objects=json.loads(row["objects"]),
    )


def load_scenes(spec: DatasetSpec = OBJECTS, root: Path | None = None, limit: int | None = None) -> list[Scene]:
    """All scenes in scene order, each with its versions in difficulty order (clean first)."""
    rows = files.read_csv(folder(spec, root) / "metadata.csv")
    grouped: dict[int, list[Picture]] = {}
    for row in rows:
        picture = _picture(row, spec)
        grouped.setdefault(picture.scene_id, []).append(picture)
    scenes = []
    for scene_id in sorted(grouped):
        pictures = tuple(sorted(grouped[scene_id], key=lambda p: p.difficulty))
        assert tuple(p.version for p in pictures) == spec.versions, f"scene {scene_id} has versions {[p.version for p in pictures]}"
        assert len({p.split for p in pictures}) == 1, f"scene {scene_id} spans several splits"
        assert len({p.answer for p in pictures}) == 1, f"scene {scene_id} has different answers across versions"
        scenes.append(Scene(scene_id, pictures[0].split, pictures))
    return scenes[:limit] if limit else scenes


def load_image(picture: Picture, spec: DatasetSpec = OBJECTS, root: Path | None = None) -> np.ndarray:
    """The picture as an (H, W, 3) uint8 array."""
    with Image.open(folder(spec, root) / picture.file_name) as image:
        return np.asarray(image.convert("RGB"))
