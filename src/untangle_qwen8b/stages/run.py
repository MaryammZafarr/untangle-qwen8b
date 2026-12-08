"""Run one Kaggle mode: fetch and check the data and the model, then each stage in order.

A stage that loads the language model runs as one process per model copy (4B: one per T4; 8B: one process over both
T4s). A training step that needs no language model but can use every GPU runs one process per GPU. A stage is
judged by the files it leaves, not by its exit code, and every step goes into results/manifest.json.
`UQ8_FETCH=0` skips the downloads and checks the data on disk (the CPU tests).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import torch

from untangle_qwen8b import files, paths
from untangle_qwen8b.editors.sae import grid
from untangle_qwen8b.settings import MODELS, PROTOCOL
from untangle_qwen8b.stages import common


@dataclass(frozen=True)
class Stage:
    module: str
    # loads the language model: one process per model copy
    gpu: bool = False
    # chunked stages: the scenes they cover
    splits: tuple[str, ...] = common.SPLITS
    # single steps: the file that marks them done
    done_file: str | None = None
    args: tuple[str, ...] = ()
    # a training step that uses every GPU without the language model
    every_gpu: bool = False
    # the SAE grid: done when every setting has its summary
    grid: bool = False
    # the cross-fit: done when every fold has its summary
    folds: bool = False


STAGES = {
    "layersweep": Stage("untangle_qwen8b.stages.layersweep", gpu=True, splits=("validation",)),
    "chooselayers": Stage("untangle_qwen8b.analysis.layers", done_file="layersweep/{model}/objects/choice.json", args=("--choose",)),
    "ceiling": Stage("untangle_qwen8b.stages.ceiling", gpu=True),
    # the bridge run takes the team's 4B layers instead of a sweep
    "fixlayers": Stage("untangle_qwen8b.stages.fixlayers", done_file="layersweep/{model}/objects/choice.json", args=("--layers", "16", "20")),
    "acts": Stage("untangle_qwen8b.stages.acts", gpu=True),
    "fitedit": Stage("untangle_qwen8b.stages.fit_editors", done_file="editors/{model}/objects/summary.json"),
    "eval_editors": Stage("untangle_qwen8b.stages.evaluate", gpu=True, splits=("validation",), args=("--rows", "editors")),
    "fitsae": Stage("untangle_qwen8b.stages.fit_sae", every_gpu=True, grid=True),
    "choosesae": Stage("untangle_qwen8b.stages.choose_sae", done_file="sae/{model}/objects/choice.json"),
    "attrib": Stage("untangle_qwen8b.stages.rank", gpu=True, splits=("validation",)),
    "ranking": Stage("untangle_qwen8b.stages.ranking", done_file="sae/{model}/objects/ranked.json"),
    "ablate": Stage("untangle_qwen8b.stages.rank", gpu=True, splits=("validation",), args=("--ablate",)),
    "eval_sweep": Stage("untangle_qwen8b.stages.evaluate", gpu=True, splits=("validation",), args=("--rows", "sweep")),
    # the probe chains every stage in one session, so it freezes stage 3's proposal itself (UQ8_FROZEN points at it)
    "proposefrozen": Stage("untangle_qwen8b.analysis.select", done_file="analysis/stats/frozen_proposal_{model}.json"),
    "crossfit": Stage("untangle_qwen8b.stages.crossfit", every_gpu=True, folds=True),
    "attrib_test": Stage("untangle_qwen8b.stages.rank", gpu=True, splits=("validation",), args=("--folds",)),
    "rankfolds": Stage("untangle_qwen8b.stages.rankfolds", done_file="test/{model}/objects/ranked.json"),
    "eval_test": Stage("untangle_qwen8b.stages.evaluate", gpu=True, splits=("train", "test"), args=("--rows", "test")),
}

MODES = {
    "layers": ["layersweep", "chooselayers", "ceiling"],
    "editors": ["acts", "fitedit", "eval_editors"],
    "bridge4b": ["fixlayers", "acts", "fitedit", "eval_editors"],
    "sae": ["acts", "fitsae", "choosesae", "attrib", "ranking", "ablate", "eval_sweep"],
    "test": ["acts", "crossfit", "attrib_test", "rankfolds", "eval_test"],
}
# the probe runs every stage on the first four scenes (three folds of one scene each)
MODES["probe"] = MODES["layers"] + MODES["editors"] + MODES["sae"][1:] + ["proposefrozen"] + MODES["test"][1:]


def workers_for(stage: Stage, model: str) -> int:
    if stage.gpu:
        return MODELS[model].copies
    if stage.every_gpu:
        return max(torch.cuda.device_count(), 1)
    return 1


def progress(name: str, stage: Stage, model: str) -> tuple[int, int]:
    """Files present and files expected when the stage is done."""
    if stage.grid:
        spec = MODELS[model]
        folder = common.stage_folder("sae", model) / f"layer{common.chosen_layers(model)[0]}"
        settings = grid(spec.sae_task, spec.plain_sizes)
        return sum((folder / f"sae_{s.name}.json").exists() for s in settings), len(settings)
    if stage.folds:
        base = common.stage_folder("test", model)
        return sum((base / f"fold{f}" / "summary.json").exists() for f in range(PROTOCOL.folds)), PROTOCOL.folds
    if stage.done_file:
        done = stage.done_file.format(model=model)
        # analysis outputs live under the analysis root (inside the results on Kaggle)
        path = paths.ANALYSIS / done.removeprefix("analysis/") if done.startswith("analysis/") else paths.RESULTS / done
        return int(path.exists()), 1
    return len(list(common.stage_folder(name, model).glob("chunk_*.csv"))), common.expected_chunks(stage.splits)


def step_record(name: str, processes: list[subprocess.Popen], began: float) -> dict:
    codes = [p.wait() for p in processes]
    return {"step": name, "exit_codes": codes, "minutes": round((time.time() - began) / 60, 2),
            "free_disk_gb": round(shutil.disk_usage(paths.RESULTS).free / 1e9)}


def main() -> None:
    parser = argparse.ArgumentParser(description="run one Kaggle mode")
    parser.add_argument("--mode", required=True, choices=list(MODES))
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    args = parser.parse_args()
    start = time.time()
    env = {**os.environ, "UQ8_START": str(start)}
    manifest = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode, "model": args.model, "steps": []}
    paths.RESULTS.mkdir(parents=True, exist_ok=True)

    def record(step: dict) -> None:
        manifest["steps"].append(step)
        files.write_json(paths.RESULTS / "manifest.json", manifest)
        print(f"step {step}", flush=True)

    offline = [] if os.environ.get("UQ8_FETCH", "1") == "1" else ["--offline"]
    for what in ["data", args.model]:
        began = time.time()
        step = step_record(f"fetch {what}", [subprocess.Popen([sys.executable, "-m", "untangle_qwen8b.stages.fetch", what, *offline], env=env)], began)
        record(step)
        # every stage needs the data and the model, so a failed fetch ends the mode before any GPU work
        if step["exit_codes"] != [0]:
            raise SystemExit(f"fetch {what} failed; stopping before any stage")

    for name in MODES[args.mode]:
        stage = STAGES[name]
        if (time.time() - start) / 3600 > PROTOCOL.stage_deadline_h:
            record({"step": name, "skipped": "deadline"})
            continue
        workers = workers_for(stage, args.model)
        began = time.time()
        processes = []
        for w in range(workers):
            worker_env = {**env, "CUDA_VISIBLE_DEVICES": str(w)} if workers > 1 else env
            command = [sys.executable, "-m", stage.module, "--model", args.model, "--worker", str(w), "--workers", str(workers), *stage.args]
            processes.append(subprocess.Popen(command, env=worker_env))
        step = step_record(name, processes, began)
        have, expected = progress(name, stage, args.model)
        step["chunks"] = f"{have}/{expected}"
        record(step)
        if have != expected:
            # a later stage needs this one complete; the run can be resumed from its results folder
            print(f"{name} is incomplete ({have}/{expected}); stopping the mode here", flush=True)
            break

    manifest["hours"] = round((time.time() - start) / 3600, 2)
    files.write_json(paths.RESULTS / "manifest.json", manifest)
    print(f"mode {args.mode} finished in {manifest['hours']} h")


if __name__ == "__main__":
    main()
