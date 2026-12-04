# Progress

Last updated 2026-12-05.

## Where things stand

The code for every stage is written, tested and committed locally. **Nothing has been pushed and no Kaggle run has
been made.** The full CPU suite (72 tests, on a tiny random-weight Qwen3-VL built from the pinned 8B config and a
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

## Decisions pending (yours, before the probe)

(a) If the sweep chooses L2, at which layer the cheap editors and the plain SAE enter the test. The code fits every
editor at the frozen layer with the frozen settings.
(b) If the sweep chooses k = "all", which plain-SAE features the plain row switches off. The code takes every feature
that fires more on cluttered tokens (the plain analogue of the candidates).
Both are listed under "Pending" in the README and need a dated entry there once settled.

## Waiting on

- From Mohid: HF access to `atml-shapes-vqa` and a read token (for the Kaggle secret `HF_TOKEN`); Part 1's raw 8B
  per-picture rows (`runs/kaggle_full8b_01`) for the cross-run check of note 6; optionally the stage-2 per-picture
  rows (`kaggle_editors_01`) for the bridge; later his 4B test headline (template in `reference/`). Also tell him the
  code lives in a separate repo.
- From you: `! gh auth login`, then your OK to create the public repo `MaryammZafarr/untangle-qwen8b` and push.

## Next steps, in order

1. Settle (a) and (b); commit the README entry.
2. Push; set `COMMIT` in `kaggle/run.py` to the pushed commit (and push that).
3. On Kaggle (browser editor, T4 × 2, internet on, secret `HF_TOKEN`): run `MODE = "probe"` (about 0.8 GPU h).
4. Download, run the health report; check the engine tolerance, the two-GPU hooks and the speed; update the budget.
   If the HF dataset keeps the scorer under another name than `vqa_scoring.py`, fix `ScorerSpec.hf_filename`; pin
   `hf_revision` to the commit the probe recorded in `data.json`.
5. When the team's 4B stage 4 is done: `bridge4b`, then `layers` → commit `frozen/qwen8b_layers.json` → `editors`
   → `sae` → commit `frozen/qwen8b_objects.json` → `test`. Health report after every session, before any number.

## Local environment

`.venv` (Python 3.14) sees the global site packages, to avoid re-downloading numpy, pandas, scipy and scikit-learn
over a slow connection; it pins its own torch 2.11.0 CPU, torchvision 0.26.0 and transformers 5.22.1, which take
precedence. After the first run has cached the 8B processor files and the scorer, run the tests with
`HF_HUB_OFFLINE=1`.
