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
| 2 | Model loading, prompt, edit hooks, shared-cache engine | done |
| 3 | Stage 1: layer sweep, ceiling, gate G1 | done |
| 4 | Stage 2: activations, cheap editors, gate G2, the 4B bridge verdict | done |
| 5 | Stage 3: autoencoders, slot ranking, sweep | done |
| 6 | Stage 4: cross-fit test, mechanism checks, comparison with 4B | |
| 7 | Kaggle launcher and the pre-registered 8B notes | |

The pre-registered 8B notes (layer rule, SAE sizes, engine tolerance, bridge criteria, cross-run checks) are
committed here **before the first Kaggle probe and before any 8B data**.

## Model facts the design relies on

- Qwen3-VL-8B (revision `0c351dd0`): width 4096, 36 decoder layers, a 27-block vision part with DeepStack taps at
  vision blocks 8, 16 and 24. A 512 px picture becomes 256 image tokens. Image token t covers the 32 px square in
  grid row t // 16 and column t % 16 (tested through the real processor).
- "The notes entering layer L" means the residual stream at the 256 image tokens as it enters decoder layer L.
- **DeepStack.** Qwen3-VL adds the picture's own DeepStack vision features to the image tokens after decoder layers
  0, 1 and 2 (transformers 5.22.1, `Qwen3VLTextModel.forward`). An edit made at layer 0, 1 or 2 is therefore
  followed by one or more additions of the picture's own (cluttered) features. In particular, the layer-2 sweep rows
  (`cut2_U`, `cut2_all`) are not fully clean after layer 2, which lowers their ceiling. Edits at layer 3 or later
  are not affected.
- Because the picture comes before the question, the image tokens never see the question (causal attention), so
  every edit is question-free.

## Layout

```
src/untangle_qwen8b/
  settings.py   every pinned value (models, dataset hashes, scorer hash, protocol constants, bridge criteria)
  paths.py      folder roots, overridable with UQ8_* environment variables
  files.py      atomic json/csv/npz writes
  data/         dataset download and checks, square masks, cross-fit folds, the official scorer
  model/        loading, the Study 3 prompt, edit and capture hooks, the shared-cache engine
  editors/      the editor interface; Nothing, Oracle, CleanSwap and the learned editors
  stages/       GPU workers (one result file per chunk of 20 scenes, resumable), fetch, and run.py (Kaggle modes)
  analysis/     scene-bootstrap statistics, the layer rule, gates, result tables, health reports
tests/          CPU tests; synthetic.py builds a small Objects-VQA with the real schema, pipeline.py runs stages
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
