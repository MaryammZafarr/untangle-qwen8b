"""A small synthetic Objects-VQA with the real schema, for tests that must not depend on the private dataset.

Targets are coloured rectangles on the left half, identical across a scene's versions; distractors are drawn on the
right half, so every target pixel equals the clean twin, as in the real data.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
from PIL import Image

from untangle_qwen8b import files
from untangle_qwen8b.data import dataset
from untangle_qwen8b.settings import IMAGE_SIZE, OBJECTS, DatasetSpec

COLOURS = {"apple": (220, 30, 30), "cat": (240, 160, 20), "dog": (120, 70, 20), "car": (30, 60, 220)}
DISTRACTORS = {
    "random_objects": [(90, 160, 90), (150, 150, 150)],
    "lookalikes": [(225, 60, 40), (230, 150, 40)],
    "text_traps": [(20, 20, 20)],
}
SPLITS = ("train", "train", "validation", "test", "train", "validation")
QUESTION = "How many apples, cats, dogs and cars are in this picture? Answer as 'apple: N, cat: N, dog: N, car: N'."


def _rect(rng: np.random.Generator, x_range: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = (int(v) for v in rng.integers(24, 64, size=2))
    x0 = int(rng.integers(x_range[0], x_range[1] - w))
    y0 = int(rng.integers(8, IMAGE_SIZE - h - 8))
    return x0, y0, w, h


def _draw(canvas: np.ndarray, x0: int, y0: int, w: int, h: int, colour: tuple[int, int, int]) -> None:
    canvas[y0:y0 + h, x0:x0 + w] = colour


def build(root: Path, n_scenes: int = 6, seed: int = 0) -> DatasetSpec:
    """Write n_scenes x 5 pictures and metadata.csv under root, and return a spec pinned to their hashes."""
    base = root / OBJECTS.folder
    (base / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for scene_id in range(1, n_scenes + 1):
        rng = np.random.default_rng([seed, scene_id])
        targets = []
        for i in range(int(rng.integers(2, 5))):
            shape = OBJECTS.classes[int(rng.integers(0, len(OBJECTS.classes)))]
            x0, y0, w, h = _rect(rng, (8, IMAGE_SIZE // 2 - 8))
            targets.append({"id": i, "role": "target", "shape": shape, "subtype": shape, "bbox": [x0, y0, x0 + w, y0 + h],
                            "_draw": (x0, y0, w, h, COLOURS[shape])})
        groups = {name: [] for name in DISTRACTORS}
        for name, colours in DISTRACTORS.items():
            for colour in colours:
                x0, y0, w, h = _rect(rng, (IMAGE_SIZE // 2 + 8, IMAGE_SIZE - 8))
                groups[name].append({"id": 100 + len(groups[name]) + 10 * list(DISTRACTORS).index(name), "role": "distractor",
                                     "shape": name, "subtype": name, "bbox": [x0, y0, x0 + w, y0 + h], "_draw": (x0, y0, w, h, colour)})
        counts = {c: sum(t["shape"] == c for t in targets) for c in OBJECTS.classes}
        answer = ", ".join(f"{c}: {counts[c]}" for c in OBJECTS.classes)
        for difficulty, version in enumerate(OBJECTS.versions):
            extra = [] if version == "clean" else sum(groups.values(), []) if version == "everything" else groups[version]
            canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, np.uint8)
            for o in targets + extra:
                _draw(canvas, *o["_draw"])
            image_id = f"obj_{scene_id:04d}_{version}"
            Image.fromarray(canvas).save(base / "images" / f"{image_id}.png")
            rows.append({
                "image_id": image_id, "file_name": f"images/{image_id}.png", "scene_id": scene_id, "version": version,
                "difficulty": difficulty, "split": SPLITS[(scene_id - 1) % len(SPLITS)], "question": QUESTION,
                "answer": answer, **{f"count_{c}": counts[c] for c in OBJECTS.classes},
                "count_total": sum(counts.values()), "num_distractors": len(extra),
                "objects": json.dumps([{k: v for k, v in o.items() if k != "_draw"} for o in targets + extra]),
            })
    files.write_csv(base / "metadata.csv", rows)
    md5, sha256 = dataset.hashes(OBJECTS, root)
    return dataclasses.replace(OBJECTS, metadata_md5=md5, images_sha256=sha256, pixels_sha256=dataset.pixel_hash(OBJECTS, root))
