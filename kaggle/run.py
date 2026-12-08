"""Kaggle launcher: clone this repo at a pinned commit, install the pinned transformers, run one mode.

Run it on T4 x2 with internet on. With DATA_SOURCE = "hf" (the default) the dataset is downloaded from Hugging Face
and checked against its pinned hashes; the run needs the HF_TOKEN secret (read access to atml-shapes-vqa), which
reaches only versions started from the browser editor (Save Version, then Save & Run All).
vqa_scoring.py always comes from the public team repo at the pinned commit (no token), checked against its pinned
sha256: that is the copy the team scores with; the Hugging Face copy is an older upload with other bytes.
DATA_SOURCE = "build" rebuilds the data with the team's generator; its PNG bytes match the pinned hash on Windows but
not on Kaggle's Linux, so it is for local use.
MODE = "datacheck" runs only the data and scorer step, on the CPU (accelerator None): use it before queueing for GPUs.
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
DATA_SOURCE = "hf"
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


check_only = MODE == "datacheck"
model, extra = ("qwen8b", {}) if check_only else MODES[MODE]
# the 8B model fills two T4s; on one it would spill to the CPU, and the probe exists to test the two-GPU split
found = len(shell("nvidia-smi -L 2>/dev/null").splitlines())
wanted = 0 if check_only else GPUS
assert found == wanted, f"found {found} GPUs, wanted {wanted} ({'accelerator None' if check_only else 'choose GPU T4 x2'})"
if DATA_SOURCE == "hf":
    from kaggle_secrets import UserSecretsClient

    try:
        hf_token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as error:
        raise SystemExit("no HF_TOKEN secret: tick it under Add-ons > Secrets and start the run from the browser "
                         f"(Save Version, then Save & Run All); runs pushed with the Kaggle CLI get no secrets ({error})")
    source_env = {"UQ8_DATA_SOURCE": "hf", "UQ8_SCORER_SOURCE": "mirror", "HF_TOKEN": hf_token}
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
if check_only:
    # the data and scorer step alone: download, both pinned hashes, the scorer's sha256, gold answers, the team's folds
    subprocess.run([sys.executable, "-m", "untangle_qwen8b.stages.fetch", "data"], env=env, check=True)
    print((RESULTS / "data.json").read_text(encoding="utf-8"))
    sys.exit(0)
subprocess.run([sys.executable, "-m", "untangle_qwen8b.stages.run", "--mode", MODE, "--model", model], env=env, check=True)
# a first health report inside the session; the official one is made after download, with the stage 1 results attached
subprocess.run([sys.executable, "-m", "untangle_qwen8b.analysis.health", str(RESULTS), "--model", model, "--name", f"kaggle_{MODE}"], env=env)
