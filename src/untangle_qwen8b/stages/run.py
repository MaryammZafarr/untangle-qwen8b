"""Run one Kaggle mode: fetch and check the data and the model, then each stage in order.

A GPU stage runs as one process per model copy (4B: one per T4; 8B: one process over both T4s). A stage is judged by
the files it leaves, not by its exit code, and every step goes into results/manifest.json.
`UQ8_FETCH=0` skips the downloads and checks the data on disk (the CPU tests).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

from untangle_qwen8b import files, paths
from untangle_qwen8b.settings import MODELS, OBJECTS, PROTOCOL
from untangle_qwen8b.stages import common


@dataclass(frozen=True)
class Stage:
    module: str
    gpu: bool
    # the splits a chunked stage covers; a single step instead names the file that marks it done
    splits: tuple[str, ...] = common.SPLITS
    done_file: str | None = None
    args: tuple[str, ...] = field(default_factory=tuple)


STAGES = {
    "layersweep": Stage("untangle_qwen8b.stages.layersweep", gpu=True, splits=("validation",)),
    "chooselayers": Stage("untangle_qwen8b.analysis.layers", gpu=False, done_file="layersweep/{model}/objects/choice.json",
                          args=("--choose",)),
    "ceiling": Stage("untangle_qwen8b.stages.ceiling", gpu=True),
    # the bridge run takes the team's 4B layers instead of a sweep
    "fixlayers": Stage("untangle_qwen8b.stages.fixlayers", gpu=False, done_file="layersweep/{model}/objects/choice.json",
                       args=("--layers", "16", "20")),
    "acts": Stage("untangle_qwen8b.stages.acts", gpu=True),
    "fitedit": Stage("untangle_qwen8b.stages.fit_editors", gpu=False, done_file="editors/{model}/objects/summary.json"),
    "eval_editors": Stage("untangle_qwen8b.stages.evaluate", gpu=True, splits=("validation",), args=("--rows", "editors")),
}

MODES = {
    "layers": ["layersweep", "chooselayers", "ceiling"],
    "editors": ["acts", "fitedit", "eval_editors"],
    "bridge4b": ["fixlayers", "acts", "fitedit", "eval_editors"],
}


def step_record(name: str, processes: list[subprocess.Popen], began: float) -> dict:
    codes = [p.wait() for p in processes]
    return {"step": name, "exit_codes": codes, "minutes": round((time.time() - began) / 60, 2),
            "free_disk_gb": round(shutil.disk_usage(paths.RESULTS).free / 1e9)}


def main() -> None:
    parser = argparse.ArgumentParser(description="run one Kaggle mode")
    parser.add_argument("--mode", required=True, choices=list(MODES))
    parser.add_argument("--model", default="qwen8b", choices=list(MODELS))
    args = parser.parse_args()
    spec = MODELS[args.model]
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
        record(step_record(f"fetch {what}", [subprocess.Popen([sys.executable, "-m", "untangle_qwen8b.stages.fetch", what, *offline], env=env)], began))

    for name in MODES[args.mode]:
        stage = STAGES[name]
        if (time.time() - start) / 3600 > PROTOCOL.stage_deadline_h:
            record({"step": name, "skipped": "deadline"})
            continue
        workers = spec.copies if stage.gpu else 1
        began = time.time()
        processes = []
        for w in range(workers):
            worker_env = {**env, "CUDA_VISIBLE_DEVICES": str(w)} if workers > 1 else env
            command = [sys.executable, "-m", stage.module, "--model", args.model, "--worker", str(w), "--workers", str(workers), *stage.args]
            processes.append(subprocess.Popen(command, env=worker_env))
        step = step_record(name, processes, began)
        if stage.done_file:
            expected, have = 1, int((paths.RESULTS / stage.done_file.format(model=args.model)).exists())
        else:
            expected = common.expected_chunks(stage.splits)
            have = len(list(common.stage_folder(name, args.model).glob("chunk_*.csv")))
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
