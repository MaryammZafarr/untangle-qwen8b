# Frozen decisions

Each Kaggle session starts with an empty results folder, so the choices one stage hands to the next are committed
here, and the commit is the timestamp that shows they were fixed before the next stage's data existed.

| File | Written by | Committed | Used by |
|---|---|---|---|
| `qwen8b_layers.json` | stage 1: `results/layersweep/qwen8b/objects/choice.json` (the layer rule, README note 2) | after the `layers` session, before `editors` | stages 2 to 4 (`chosen_layers`) |
| `qwen8b_objects.json` | stage 3: `analysis/stats/frozen_proposal_qwen8b.json` (rules 9.4 and 9.8) | after the `sae` session, before `test` | stage 4 (`crossfit`, `rankfolds`, `evaluate --rows test`) |

Copy the file unchanged, run the tests, commit, push, and set `COMMIT` in `kaggle/run.py` to that commit before the
next session. Nothing here changes after the test has been run.
