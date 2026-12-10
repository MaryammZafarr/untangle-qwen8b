# Progress

Last updated 2026-12-10.

## Where things stand

The code for every stage is written, tested and pushed. The first Kaggle probe (2026-12-08) stopped at its first step:
the HF token had no access to the private `atml-shapes-vqa` org. The data is now rebuilt on Kaggle by the team's own
generator, but on Kaggle its PNG bytes differ from the pinned hash, so with HF access now in place the run downloads
from Hugging Face again (README change log, 2026-12-08). The full CPU suite (72 tests, on a tiny random-weight Qwen3-VL built from the pinned 8B config and a
synthetic Objects-VQA with the real schema) passes offline in about 16 minutes, including every Kaggle mode and the
probe chain end to end.

| Milestone | Commit | What |
|---|---|---|
| 1 | `2c53534` | settings, data access with hash checks, square masks, folds (reproduce the team's exactly), the official scorer |
| 2 | `64cd696` | loader, Study 3 prompt, edit and capture hooks, the shared-cache engine |
| 3 | `9057fcf` | stage 1: layer sweep, layer rule, ceiling, gate G1, health report |
| 4 | `4c42f77` | stage 2: activations, pairs, linear editors, MLP, evaluation, gate G2, bridge verdict |
| 5 | `72dbc47` | stage 3: partitioned and plain SAEs, grid, choice, attribution, ranking, sweep, rule 9.8 |
| 6 | `48f0a6b` | stage 4: cross-fit, per-fold ranking, mechanism features, the test, the 8B against 4B comparison |
| 7 | this commit | Kaggle launcher, probe mode, `frozen/`, README pre-registration (notes 1 to 8), this file |

## What the CPU tests prove, and what only the GPU can

Proved on the CPU: the engine's answers equal plain `generate` exactly and its cached log p equals a full forward
pass within 1e-5; A, D and "nothing" rows equal their plain rows; an edit reads exactly its source's notes at its
layer; image token t covers square t (through the real processor); ridge reduces to weighted least squares;
attribution matches a finite difference within 10%; every stage resumes, and every mode runs end to end.

Only the Kaggle probe can show: the edit, capture and gradient hooks on a model split over two T4s; exact (not just
close) identity checks in float16; the engine tolerance of README note 4 on the real model; the real speed, which
sets the final GPU budget (planned: about 20.3 GPU h of the 30).

## Bugs found and fixed while building

- `.gitignore` had `data/`, which also hid the `src/untangle_qwen8b/data` package; rules are now anchored to the root.
- `fit_mlp(epochs=0)` trained for the maximum number of epochs (`0 or max` is `max`).
- `wide()` used `pivot_table(dropna=False)`, which invents rows for every combination of scene, picture, version and
  split (288 rows for 12 pictures); it now pivots with `unstack`, and a unit test pins its shape.
- Log p was rounded to 6 decimals in the result files, so an "exact" check could only be exact on rounded numbers; it
  is now stored at full precision.

## Settled before the probe

README note 9: (a) if the sweep chooses L2, every editor of the test is fitted at L2 with the settings chosen at L1;
(b) if it chooses k = "all", the plain-SAE row switches off as many features as the partitioned SAE has clutter
slots, top by cluttered-minus-clean gap.

## Waiting on

- From Mohid: HF access to `atml-shapes-vqa` and a read token (for the Kaggle secret `HF_TOKEN`); Part 1's raw 8B
  per-picture rows (`runs/kaggle_full8b_01`) for the cross-run check of note 6; optionally the stage-2 per-picture
  rows (`kaggle_editors_01`) for the bridge; later his 4B test headline (template in `reference/`). Also tell him the
  code lives in a separate repo.

The repo is public at https://github.com/MaryammZafarr/untangle-qwen8b.

## Next steps, in order

The data check passed (Kaggle version 8; data from Hugging Face commit `416a4894…`). The probe (version 10) ran every
stage and passed every check except note 4's engine limits, which led to full-forward scoring (README change log,
2026-12-09). The probe at `506a325` (version 12, 0.52 GPU h) passed every check; `hf_revision` is pinned to
`416a4894d6a11cb6cd687b3db03978040badb466`.

Two Kaggle weeks (30 GPU h each; README table):

1. Week 1: the probe and `layers` are done (`layers`: Kaggle version 15, 6.9 GPU h, every check passed; L1 = 16,
   L2 = 20, committed as `frozen/qwen8b_layers.json`). Next `editors` (about 2.2 GPU h) → `sae` → commit
   `frozen/qwen8b_objects.json` (about 16 GPU h with the probe).
2. Week 2: `test`, then `bridge4b` (about 14 GPU h). Health report after every session, before any number.

## Local environment

`.venv` (Python 3.14) sees the global site packages, to avoid re-downloading numpy, pandas, scipy and scikit-learn
over a slow connection; it pins its own torch 2.11.0 CPU, torchvision 0.26.0 and transformers 5.22.1, which take
precedence. After the first run has cached the 8B processor files and the scorer, run the tests with
`HF_HUB_OFFLINE=1`.
