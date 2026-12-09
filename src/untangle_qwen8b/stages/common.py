"""What every stage worker shares: arguments, scene chunks, the deadline, the loaded model, and the result rows.

A chunk is a run of consecutive scenes; worker w of n handles chunks k with k % n == w. A chunk whose result file
exists is skipped, so a run that stopped at Kaggle's time limit continues where it stopped.
"""

import argparse
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from untangle_qwen8b import files, paths
from untangle_qwen8b.data import dataset, scorer
from untangle_qwen8b.data.dataset import Picture, Scene
from untangle_qwen8b.data.squares import SquareMasks, square_masks
from untangle_qwen8b.model import load
from untangle_qwen8b.model.prompt import batch_inputs, continuation, image_positions, prompt_text
from untangle_qwen8b.settings import MODELS, OBJECTS, PROTOCOL, ModelSpec

SPLITS = ("train", "validation", "test")


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default="qwen8b", choices=list(MODELS))
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    return p


def scene_limit() -> int | None:
    """Probe runs and tests use only the first few scenes."""
    return int(os.environ.get("UQ8_SCENES", "0")) or None


def stage_scenes(splits: Sequence[str] = SPLITS) -> list[Scene]:
    return [s for s in dataset.load_scenes(OBJECTS, limit=scene_limit()) if s.split in splits]


def chunks(scenes: Sequence[Scene], size: int = PROTOCOL.chunk) -> list[list[Scene]]:
    return [list(scenes[i:i + size]) for i in range(0, len(scenes), size)]


def expected_chunks(splits: Sequence[str] = SPLITS) -> int:
    return math.ceil(len(stage_scenes(splits)) / PROTOCOL.chunk)


def past_deadline() -> bool:
    start = float(os.environ.get("UQ8_START", str(time.time())))
    return (time.time() - start) / 3600 > PROTOCOL.chunk_deadline_h


def stage_folder(stage: str, model: str) -> Path:
    return paths.RESULTS / stage / model / OBJECTS.name


def chosen_layers(model: str) -> tuple[int, int]:
    """L1 and L2: from this run's layer choice when it made one, otherwise as committed to frozen/ after stage 1
    (later Kaggle sessions start with an empty results folder)."""
    here = stage_folder("layersweep", model) / "choice.json"
    committed = paths.ROOT / "frozen" / f"{model}_layers.json"
    assert here.exists() or committed.exists(), f"no layer choice: run stage 1, then commit its choice.json as {committed}"
    choice = files.read_json(here if here.exists() else committed)
    return choice["L1"], choice["L2"]


@dataclass
class Context:
    """One worker's model, processor and scorer, loaded once."""

    spec: ModelSpec
    model: Any
    processor: Any
    scorer: ModuleType

    @classmethod
    def load(cls, model_name: str) -> "Context":
        spec = MODELS[model_name]
        model, processor = load.load(spec)
        source = os.environ.get("UQ8_SCORER_SOURCE", "hf")
        official = scorer.load(scorer.fetch(source, token=os.environ.get("HF_TOKEN")))
        return cls(spec, model, processor, official)


@dataclass
class PictureBatch:
    """Everything a stage needs to run one cluttered (or clean) picture through the model."""

    scene: Scene
    picture: Picture
    clean_image: np.ndarray
    image: np.ndarray
    masks: SquareMasks
    prompt: str
    gold: list[int]

    def inputs(self, ctx: Context, rows: int, clean_first: bool = True):
        """Row 0 is the clean picture (the source of clean notes) and every other row this picture."""
        pictures = ([self.clean_image] if clean_first else [self.image]) + [self.image] * (rows - 1)
        inputs = batch_inputs(ctx.processor, self.prompt, pictures, ctx.model.device)
        return inputs, image_positions(ctx.model, inputs["input_ids"])


def picture_batches(ctx: Context, scene: Scene, include_clean: bool = False) -> list[PictureBatch]:
    clean_image = dataset.load_image(scene.clean, OBJECTS)
    prompt = prompt_text(ctx.processor, scene.clean.question, OBJECTS.prefill)
    gold = continuation(ctx.processor, scene.clean.answer, OBJECTS.prefill)
    out = []
    for picture in (scene.pictures if include_clean else scene.cluttered):
        image = clean_image if picture.version == "clean" else dataset.load_image(picture, OBJECTS)
        out.append(PictureBatch(scene, picture, clean_image, image, square_masks(clean_image, image, picture.objects), prompt, gold))
    return out


def result_rows(ctx: Context, batch: PictureBatch, names: Sequence[str], logprob: Sequence[float],
                greedy_gold: Sequence[bool], texts: Sequence[str] | None = None, new_tokens: Sequence[int] | None = None,
                checks: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """One row per condition, in the same layout for every stage. Score-only rows leave the answer columns empty."""
    checks = checks or {}
    rows = []
    for i, name in enumerate(names):
        row = {
            "model": ctx.spec.name, "image_id": batch.picture.image_id, "scene_id": batch.scene.scene_id,
            "version": batch.picture.version, "split": batch.scene.split, "condition": name,
            # full precision, so the exact cross-run checks (oracle against the ceiling) are really exact
            "logprob": float(logprob[i]), "greedy_gold": bool(greedy_gold[i]),
            "answer": "", "parsed": "", "exact_match": "", "abs_error": "", "total_bias": "", "new_tokens": "",
            "check": checks.get(name, ""), **batch.masks.counts(),
        }
        if texts is not None:
            scored = scorer.score(ctx.scorer, OBJECTS.prefill, texts[i], batch.picture.counts)
            row.update(answer=OBJECTS.prefill + texts[i].rstrip(), parsed=scored["parsed"], exact_match=scored["exact_match"],
                       abs_error=scored["abs_error"], total_bias=scored["total_bias"], new_tokens=new_tokens[i])
        rows.append(row)
    return rows


def engine_row(batch: PictureBatch, gap) -> dict[str, Any]:
    """One row of a stage's engine-check file (README note 4)."""
    return {"image_id": batch.picture.image_id, "max_gap": gap.max_gap, "mean_gap": gap.mean_gap, "rows": gap.rows,
            "greedy_gold_equal": gap.greedy_gold_equal, "answers_equal": gap.answers_equal}


def run_chunks(stage: str, args: argparse.Namespace, scenes: Sequence[Scene],
               handle: Callable[[Scene, int], Mapping[str, list[dict]]],
               also_needed: Callable[[int], bool] = lambda k: True) -> None:
    """Run this worker's chunks; `handle(scene, picture_offset)` returns rows per file prefix ("chunk" is required).

    picture_offset counts the cluttered pictures before this scene in the stage, so the first pictures of a run can
    get the extra checks. A chunk is done when its result file exists and `also_needed(k)` holds (the activations,
    which live outside the downloaded results, must exist too).
    """
    folder = stage_folder(stage, args.model)
    started = time.time()
    done = 0
    all_chunks = chunks(scenes)
    for k, chunk in enumerate(all_chunks):
        if k % args.workers != args.worker or ((folder / files.chunk_name(k, "csv")).exists() and also_needed(k)):
            continue
        if past_deadline():
            print(f"{stage} {args.model}: stopping at the deadline before chunk {k}")
            break
        out: dict[str, list[dict]] = {}
        for scene in chunk:
            offset = 4 * sum(len(c) for c in all_chunks[:k]) + 4 * chunk.index(scene)
            for prefix, rows in handle(scene, offset).items():
                out.setdefault(prefix, []).extend(rows)
        for prefix, rows in out.items():
            if prefix != "chunk" and rows:
                files.write_csv(folder / f"{prefix}_{k:03d}.csv", rows)
        # written last: its existence marks the chunk as done (an empty file when the chunk has nothing to record)
        if out["chunk"]:
            files.write_csv(folder / files.chunk_name(k, "csv"), out["chunk"])
        else:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / files.chunk_name(k, "csv")).write_text("", encoding="utf-8")
        done += 1
    print(f"{stage} {args.model} worker {args.worker}: {done} new chunks of {len(all_chunks)} in {(time.time() - started) / 60:.1f} min")
