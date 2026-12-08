"""Kaggle launcher: clone this repo at a pinned commit, install the pinned transformers, run one mode.

Run it on T4 x2 with internet on. With DATA_SOURCE = "build" the dataset is rebuilt by the team's own generator at
the pinned team commit and must match the pinned hashes, and the scorer comes from the team repo at that commit, so
no secret is needed and `kaggle kernels push` can start the run. With DATA_SOURCE = "hf" the run needs the HF_TOKEN
secret (read access to atml-shapes-vqa), which reaches only versions started from the browser editor (Save Version,
then Save & Run All).
Set MODE and COMMIT below before each session. A session that stopped early continues when its results folder is
attached as a private dataset named uq8-partial.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODE = "probe"
COMMIT = "SET-ME-AFTER-THE-PUSH"
DATA_SOURCE = "build"
GPUS = 2
REPO = "https://github.com/MaryammZafarr/untangle-qwen8b.git"
INSTALL = ["transformers==5.22.1"]

CODE = Path("/tmp/uq8_code")
RESULTS = Path("/kaggle/working/results")
RESUME = Path("/kaggle/input/uq8-partial/results")
# large files stay outside the downloaded results
SCRATCH = {"UQ8_MODELS": "/tmp/uq8_models", "UQ8_DATA": "/tmp/uq8_data", "UQ8_ACTS": "/tmp/uq8_acts", "UQ8_CACHE": "/tmp/uq8_cache"}

# model and extra environment per mode; the probe runs every stage on the first four scenes (three folds of one)
MODES = {
    "probe": ("qwen8b", {"UQ8_SCENES": "4", "UQ8_CHUNK": "1", "UQ8_FOLDS": "3",
                         "UQ8_FROZEN": str(RESULTS / "analysis" / "stats" / "frozen_proposal_qwen8b.json")}),
    "layers": ("qwen8b", {}),
    "editors": ("qwen8b", {}),
    "sae": ("qwen8b", {}),
    "test": ("qwen8b", {}),
    "bridge4b": ("qwen4b", {}),
}


def shell(command: str) -> str:
    return subprocess.run(command, shell=True, capture_output=True, text=True, executable="/bin/bash").stdout.strip()


model, extra = MODES[MODE]
# the 8B model fills two T4s; on one it would spill to the CPU, and the probe exists to test the two-GPU split
found = len(shell("nvidia-smi -L").splitlines())
assert found == GPUS, f"found {found} GPUs, wanted {GPUS} (choose GPU T4 x2)"
if DATA_SOURCE == "hf":
    from kaggle_secrets import UserSecretsClient

    source_env = {"UQ8_DATA_SOURCE": "hf", "UQ8_SCORER_SOURCE": "hf", "HF_TOKEN": UserSecretsClient().get_secret("HF_TOKEN")}
else:
    source_env = {"UQ8_DATA_SOURCE": "build", "UQ8_SCORER_SOURCE": "mirror"}
subprocess.run(["git", "clone", "--quiet", REPO, str(CODE)], check=True)
subprocess.run(["git", "-C", str(CODE), "checkout", "--quiet", "--detach", COMMIT], check=True)
head = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
assert head == COMMIT, f"checked out {head} instead of {COMMIT}"
print(f"code at commit {head}")

started = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *INSTALL], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "-e", str(CODE)], check=True)
print(f"installed packages in {(time.time() - started) / 60:.1f} min")

RESULTS.mkdir(parents=True, exist_ok=True)
if RESUME.exists():
    shutil.copytree(RESUME, RESULTS, dirs_exist_ok=True)
    print(f"continuing from {RESUME}")
(RESULTS / "environment.json").write_text(json.dumps({
    "mode": MODE, "model": model, "commit": COMMIT, "data_source": DATA_SOURCE, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "gpus": shell("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
    "packages": shell("pip list 2>/dev/null | grep -i -E '^(torch|torchvision|transformers|tokenizers|huggingface.hub|accelerate|safetensors|numpy|pandas|scikit-learn|pillow) '"),
    "python": sys.version,
}, indent=1), encoding="utf-8")

env = {**os.environ, **SCRATCH, **extra, **source_env, "UQ8_RESULTS": str(RESULTS), "UQ8_ANALYSIS": str(RESULTS / "analysis")}
subprocess.run([sys.executable, "-m", "untangle_qwen8b.stages.run", "--mode", MODE, "--model", model], env=env, check=True)
# a first health report inside the session; the official one is made after download, with the stage 1 results attached
subprocess.run([sys.executable, "-m", "untangle_qwen8b.analysis.health", str(RESULTS), "--model", model, "--name", f"kaggle_{MODE}"], env=env)
