# untangle-qwen8b

An independent replication of Part 2 of *Seeing Through the Clutter* (ATML, Group 16) on **Qwen3-VL-8B-Instruct**.

Part 2 asks RQ3: can an autoencoder whose clutter slots are fixed in advance remove the clutter leak inside a
vision-language model and raise accuracy? The team's main run is on Qwen3-VL-4B
([Mohidali2005/seeing-through-the-clutter](https://github.com/Mohidali2005/seeing-through-the-clutter), `part2/`).
This repo is a separate implementation that shares none of that code. It follows the same frozen rules
(`part2/RULES.md`, pinned in `settings.py`), so the two runs can be compared: which one did better, and why.

The only outside code is the dataset's official scorer `vqa_scoring.py`, which defines accuracy. It is loaded by
file and checked against its pinned sha256.

## Status

| Milestone | What | State |
|---|---|---|
| 1 | Scaffold, settings, data access, square masks, folds, scorer | done |
| 2 | Model loading, prompt, edit hooks, shared-cache engine | |
| 3 | Stage 1: layer sweep, ceiling, gate G1 | |
| 4 | Stage 2: activations, cheap editors, gate G2 | |
| 5 | Stage 3: autoencoders, slot ranking, sweep | |
| 6 | Stage 4: cross-fit test, mechanism checks, comparison with 4B | |
| 7 | Kaggle launcher and the pre-registered 8B notes | |

The pre-registered 8B notes (layer rule, SAE sizes, engine tolerance, bridge criteria, cross-run checks) are
committed here **before the first Kaggle probe and before any 8B data**.

## Layout

```
src/untangle_qwen8b/
  settings.py   every pinned value (models, dataset hashes, scorer hash, protocol constants, bridge criteria)
  paths.py      folder roots, overridable with UQ8_* environment variables
  files.py      atomic json/csv/npz writes
  data/         dataset download and checks, square masks, cross-fit folds, the official scorer
tests/          CPU tests; synthetic.py builds a small Objects-VQA with the real schema
reference/      team_folds.csv: the team's cross-fit folds at the pinned commit (data used to check ours)
```

## Running the tests

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e .[test]
.venv\Scripts\python -m pytest
```

Tests marked `network` download pinned public files once into `cache/`.
