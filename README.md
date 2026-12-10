# untangle-qwen8b

An independent replication of Part 2 of *Seeing Through the Clutter* (ATML, Group 16) on **Qwen3-VL-8B-Instruct**.

Part 2 asks RQ3: can an autoencoder whose clutter slots are fixed in advance remove the clutter leak inside a
vision-language model and raise accuracy? The team's main run is on Qwen3-VL-4B
([Mohidali2005/seeing-through-the-clutter](https://github.com/Mohidali2005/seeing-through-the-clutter), `part2/`).
This repo is a separate implementation that shares none of that code. It follows the same frozen rules
(`part2/RULES.md`, pinned below), so the two runs can be compared: which one did better, and why.

The only outside code is the dataset's official scorer `vqa_scoring.py`, which defines accuracy, and the dataset's own
generator `generate_objects_dataset.py`, which is run as it is to rebuild the data when the Hugging Face copy is not
reachable. Both come from the team repo at the pinned commit and are checked against their pinned sha256; the rebuilt
data must match the dataset's pinned hashes (metadata md5 and the sha256 of every image's bytes) exactly.

## Status

| Milestone | What | State |
|---|---|---|
| 1 | Scaffold, settings, data access, square masks, folds, scorer | done |
| 2 | Model loading, prompt, edit hooks, shared-cache engine | done |
| 3 | Stage 1: layer sweep, ceiling, gate G1 | done |
| 4 | Stage 2: activations, cheap editors, gate G2, the 4B bridge verdict | done |
| 5 | Stage 3: autoencoders, slot ranking, sweep | done |
| 6 | Stage 4: cross-fit test, mechanism checks, comparison with 4B | done |
| 7 | Kaggle launcher and the pre-registered 8B notes | done |

No Kaggle run has been made yet. The notes below (1 to 9) are committed before the first probe and before any 8B data.
`PROGRESS.md` records where things stand and what comes next.

## Pre-registered 8B notes

These restate nothing from `part2/RULES.md`; they settle only what RULES.md leaves open for a second model, or
what this implementation does differently. Any change after this commit is logged at the end, with its date and reason.

1. **Rules followed.** `part2/RULES.md` at team commit `b711be2129aaa3807f37ebbb514ea00ac9aea292` (sections 1 to 9 and
   the change log to 2026-12-04). Before the full runs, entries added to its change log by the end of the team's
   stage 4 are read and, if they bear on 8B, adopted here with a dated entry.
2. **Layer rule (two steps, validation only).** 1a: on the 75 validation scenes (300 cluttered pictures), score
   without answering, for L in {2, 4, 6, 8, 10, 12, 16, 20, 24, 28}, the rows `cutL_all` (clean notes at layer L for
   all 256 image tokens) and `cutL_U` (untouched squares only). share(L) = sum(log p of `cutL_all` − log p of A) /
   sum(log p of the clean picture − log p of A), pooled, with a 95% range from 10,000 scene resamples.
   **L1** is the deepest sweep layer whose range starts at or above 0.90; **L2** the next sweep layer deeper (the next
   shallower if L1 is 28). If no layer qualifies, L1 is the layer with the largest share and L2 the next deeper.
   `cutL_U` is reported beside each layer. 1b: the answered ceiling rows (A, D, `cutL_U`, `cutL_all` at L1 and L2) on
   all 500 scenes; gate G1 as in RULES section 6 with `cutL1_all`. The training scenes are not used for the choice
   because the cross-fit test reuses them.
3. **SAE sizes at width 4096.** Partitioned task block 6,144 slots; plain SAEs 6,144 and 12,288 slots. These are 1.5×
   and 3.0× the width; the team's 4B used 1.6× and 3.2× of 2,560. Clutter block 128 or 256 slots, k = 32, the λ1 grid,
   AuxK 512 and the MLP's hidden 2,048 are unchanged. Reason: the edit uses only the clutter block, so scaling the
   task dictionaries keeps the 4B against 8B comparison fair without changing the edit.
4. **The shared-cache engine and its tolerance.** Answers come from Hugging Face's `generate`, unchanged. The log p of
   the correct answer is scored from the same cache: the first token from the raw logits of the first generation
   step, the rest by one cached forward pass with the edit hook off. Checked in the probe and on the first 20
   cluttered pictures of every answered stage: the engine's answers equal a separate plain `generate` exactly; cached
   against full-forward log p, largest gap ≤ 0.05 nats and mean gap ≤ 0.005 nats over all rows; greedy-gold flags
   identical. (Batch rounding alone moved per-picture log p by up to 0.031 nats between the team's ceiling run and
   Part 1.) CPU tests: exact to 1e-5 in float32. If the probe fails this, every row is scored by a full forward pass
   instead (about 5 more GPU hours) and this is logged.
5. **Bridge run (this implementation's stage 2 on Qwen3-VL-4B at layer 16, 75 validation scenes) must show:** the
   plain clean, A and oracle rows within 3 pictures of the team's counts (74/75, 145/300, 295/300), or identical answers
   on at least 99% of pictures if the team's per-picture rows are shared (batch rounding alone changed about 0.45% of
   cluttered answers between the team's ceiling run and Part 1); lin_a and lin_b choosing the team's settings (k = 1;
   rank 16, strength 0.1); the gain over A inside the team's 95% ranges (lin_a [−10.3, −4.3], lin_b [1.3, 7.3], MLP
   [29.7, 41.7] points). mlp_random is reported, not judged. If any criterion fails, no 8B result is read until the
   cause is found and logged here.
6. **Cross-run checks for 8B.** The team's `cut16_U`-against-Part-1 check does not exist for 8B (Part 1's 8B run had
   no layer sweep). Instead: the plain clean and cluttered answers of the ceiling run equal Part 1's 8B answers on at
   least 99% of pictures, and the square counts per picture equal Part 1's (both need Part 1's per-picture rows).
   Without them: plain accuracy per version within 1.0 point of Part 1's published 8B numbers (clean 98.2,
   random_objects 92.8, lookalikes 35.4, text_traps 79.8, everything 22.8).
7. **Stage 4 details RULES.md leaves open.** Every editor of the test is fitted per fold at the frozen layer with the
   frozen settings and epochs. When k is a number, each fold's clutter slots are ranked by attribution on the
   validation pictures, as in stage 3 (each fold's SAE is new); one gradient per picture serves all five folds. The
   random-slots control switches off as many clutter slots as the SAE edit does. The untouched-only row applies the
   chosen SAE edit only to squares whose pixels equal the clean twin's; it is a reference row, like `cutL_U`. Probe 2
   uses, per cluttered picture, the mean of h′ − h_c (and h − h_c) over its untouched squares.
8. **DeepStack.** Qwen3-VL adds the picture's own DeepStack vision features to the image tokens after decoder layers
   0, 1 and 2, so an edit at layer 2 or earlier is followed by one or more additions of the cluttered features. The
   layer-2 sweep rows are therefore not fully clean after layer 2, which lowers their share. Edits at layer 3 or later
   are not affected.

9. **Two cases RULES.md leaves open, settled before any data.** (a) If the sweep chooses L2, the cheap editors and the
   plain SAE are fitted at L2 with the settings chosen at L1 (the same k, rank, strength and epochs), just as the
   partitioned SAE's setting is chosen at L1 and retrained at L2 (rule 9.6); every row of the test edits the same
   layer. (b) If the sweep chooses k = "all", the plain-SAE row switches off as many features as the partitioned SAE
   has clutter slots (128 or 256), those with the largest cluttered-minus-clean activation on the training scenes
   (rule 9.9), so both edits remove the same number of features.

## Model facts the design relies on

- Qwen3-VL-8B (revision `0c351dd0`): width 4096, 36 decoder layers, a 27-block vision part with DeepStack taps at
  vision blocks 8, 16 and 24. A 512 px picture becomes 256 image tokens; token t covers the 32 px square in grid row
  t // 16 and column t % 16 (tested through the real processor).
- "The notes entering layer L" means the residual stream at the 256 image tokens as it enters decoder layer L.
- The picture comes before the question, so the image tokens never see the question and every edit is question-free.

## Sessions and GPU budget (from the probe's measured speed, with full-forward scoring)

Estimates scale the probe's (Kaggle version 10) per-picture times to the full runs; training times are scaled
linearly to the 50-epoch cap, so they are upper ends. Kaggle gives 30 GPU h a week, so the runs take two weeks.

| Week | Kaggle mode | Stages | Estimate (GPU h) | Commit afterwards |
|---|---|---|---|---|
| 1 | `probe` | every stage on 4 scenes (3 folds of one scene), engine check on the real model | 0.5 | the probe's health report |
| 1 | `layers` | 1a layer sweep (validation), layer rule, 1b ceiling (500 scenes) | 6.9 | `frozen/qwen8b_layers.json` |
| 1 | `editors` | activations, cheap editors, evaluation on validation, gate G2 | 2.2 | health report, stats |
| 1 | `sae` | activations, SAE grid, choice, attribution, ranking, ablation, sweep | 6.6 (5–8) | `frozen/qwen8b_objects.json` |
| 2 | `test` | activations, cross-fit, per-fold ranking, mechanism features, the test | 12.8 (11–15) | health report, then read the test |
| 2 | `bridge4b` | stage 2 on Qwen3-VL-4B at layer 16 | 0.8 | the bridge verdict |
| | | **total** | **≈ 30 (26–34): week 1 ≈ 16, week 2 ≈ 14** | |

Full runs wait until the team's 4B stage 4 is done. After each session: download `results/`, keep it under
`runs/<session>/` (not committed), run the health report, and read no number before every check passes.

## Running

On Kaggle (internet on, secret `HF_TOKEN` ticked): set `MODE` and `COMMIT` in `kaggle/run.py` and start it from the
browser editor (Save Version, then Save & Run All), as only those runs receive secrets. First `MODE = "datacheck"`
with accelerator None (download, hashes, scorer, gold answers, folds), then the GPU modes on T4 × 2.

Locally, on a downloaded results folder:

```
python -m untangle_qwen8b.analysis.health runs/layers/results --part1 <Part 1 8B swap rows>
python -m untangle_qwen8b.analysis.layers runs/layers/results
python -m untangle_qwen8b.analysis.ceiling runs/layers/results
python -m untangle_qwen8b.analysis.health runs/editors/results --ceiling runs/layers/results
python -m untangle_qwen8b.analysis.editors runs/editors/results
python -m untangle_qwen8b.analysis.select runs/sae/results --editors runs/editors/results
python -m untangle_qwen8b.analysis.test runs/test/results --ceiling runs/layers/results
python -m untangle_qwen8b.analysis.bridge runs/bridge4b/results
python -m untangle_qwen8b.analysis.compare --team <team 4B headline csv>
```

## Layout

```
src/untangle_qwen8b/
  settings.py   every pinned value (models, dataset hashes, scorer hash, protocol constants, bridge criteria)
  paths.py      folder roots, overridable with UQ8_* environment variables
  files.py      atomic json/csv/npz writes
  data/         dataset download and checks, square masks, cross-fit folds, the official scorer
  model/        loading, the Study 3 prompt, edit, capture and gradient hooks, the answering engine, attribution
  editors/      the editor interface; Nothing, Oracle, CleanSwap, the linear editors, the MLP, the SAEs, controls
  stages/       GPU workers (one result file per chunk of 20 scenes, resumable), fetch, and run.py (Kaggle modes)
  analysis/     scene-bootstrap statistics, the layer rule, gates, result tables, health reports, the comparison
kaggle/         the launcher
frozen/         decisions handed from one session to the next, committed before the next session
reference/      the team's folds (to check ours) and the template for the team's 4B headline numbers
tests/          CPU tests on a tiny random Qwen3-VL and a synthetic Objects-VQA; every Kaggle mode runs end to end
```

## Tests

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e .[test]
.venv\Scripts\python -m pytest
```

Tests marked `network` download pinned public files once into `cache/` (the 8B processor files and the scorer).

## Change log

- 2026-12-05: notes 1 to 8 written, before any 8B data.
- 2026-12-05: note 9 added (the two cases that were pending), before the probe and before any 8B data.
- 2026-12-08: data source. The first probe stopped at its first step because the HF token used had no access to the
  private `atml-shapes-vqa` org. The data is now rebuilt on Kaggle by the team's own seeded generator at the pinned
  team commit (sha256 checked) and must match the same pinned hashes as before, so the pictures are byte-identical
  to the Hugging Face copy (checked locally with Pillow 12.2 and 13.0). The scorer comes from the team repo at the
  pinned commit, also sha256 checked. No rule or setting changes; no 8B data had been produced.
- 2026-12-08: back to Hugging Face. On Kaggle's Linux the rebuild gave other PNG bytes than the pinned hash (Pillow
  there compresses with zlib 1.3, the Windows wheel with zlib-ng), so the rebuild stays for local use only. With read
  access to `atml-shapes-vqa` now in place, Kaggle downloads `objects_vqa.zip` and `vqa_scoring.py` from Hugging Face
  again and checks them against the unchanged pinned hashes (metadata md5, image-bytes sha256, scorer sha256). A
  pixel-based check tried briefly (`7e4cf3a`) was reverted before any run used it.
- 2026-12-09: scorer source. The data check (Kaggle version 7) downloaded and verified the data, then refused the
  Hugging Face `vqa_scoring.py` (sha256 `01eeddaf…`, uploaded 2026-11-05). The pinned hash is the team repo's
  `scripts/vqa_scoring.py` (commit `fbc26a1`, 2026-11-08, unchanged since), which RULES.md names and the team's code
  imports. The repo copy adds Lines-VQA functions and moves the count table into a function; `parse_answer`,
  `score_answer` and `counts_from_row` are identical, and both copies give the same result on 20,000 test answers.
  The scorer now always comes from the team repo at the pinned commit; the pinned hash and the check are unchanged.
- 2026-12-09: probe fold count. The first GPU probe (Kaggle version 9) stopped in the data step: it checks all 500
  scenes against the team's folds, but used the probe's `UQ8_FOLDS=3`, and 425 scenes do not cut into 3 equal folds.
  The team check now always uses the unshrunk protocol (5 folds, seed 0); the probe's own 3 folds still apply to its
  4 scenes. No rule, setting or fold changes; no model stage had run.
- 2026-12-09: note 4's fallback. The probe (Kaggle version 10, commit `8414c85`) failed note 4 in the ceiling
  (largest gap 0.0609, mean over all rows 0.0062) and the test evaluation (0.0931, 0.0115); answers and greedy-gold
  flags were identical everywhere. Cause: the model's logits are float16, and for these answers they lie between 32
  and 64, where float16 values are 1/32 apart. On wrong-answer rows log p is about the gold logit minus the top logit,
  so it moves in whole steps of 1/32; the cached pass and the full pass use different matrix shapes, so now and then a
  logit lands one step away. Every gap was about 1, 2 or 3 such steps (0.03125, 0.0609, 0.0931), per-picture means
  were exact fractions of a step (0.01953125 = 5/8 of 1/32), and pictures whose rows all had log p near 0 showed no
  gap. Every exact check passed (A, D and nothing equal their plain rows, oracle equals the ceiling's `cut_all`, the
  edit inside the model equals the editor's output). As note 4 fixes, every row's log p is now scored by a full
  forward pass with the same edits, as the team does; answers still come from `generate`, and the limits are
  unchanged. The engine check now compares that score with a second full pass and the answers with a plain
  `generate`. The health report also measured the mean gap as the largest per-picture mean rather than over all rows
  as note 4 says; it now takes the mean over all rows (under that reading the probe's editor and sweep evaluations
  had passed). Cost: about 6 to 7 more GPU hours, so the runs are planned over two Kaggle weeks (table above). No
  8B result had been read.
- 2026-12-09: the probe at `506a325` (Kaggle version 12, 0.52 GPU h) passed every check, with engine gaps of 0 in all
  four answered stages. The dataset revision is pinned to the Hugging Face commit every run so far downloaded and
  verified (`416a4894`); the pinned hashes still bind the bytes.
- 2026-12-10: the `layers` session at `c313cba` (Kaggle version 15, 6.9 GPU h) passed every check, in its own report
  and again locally on the downloaded results (the two reports are identical). The layer rule of note 2 chose
  L1 = 16 and L2 = 20; its `choice.json` is committed unchanged as `frozen/qwen8b_layers.json`, before any stage 2
  data exists.
