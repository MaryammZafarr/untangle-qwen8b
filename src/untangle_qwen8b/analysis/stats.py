"""Scene-bootstrap statistics (RULES section 2).

Every quantity is a ratio of sums over pictures (an accuracy, a mean gain, a share of the gap). Its 95% range comes
from resampling whole scenes with replacement, the same resamples for every quantity of a table.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from untangle_qwen8b import files
from untangle_qwen8b.settings import PROTOCOL

BOOLEAN_COLUMNS = ["exact_match", "parsed", "greedy_gold"]
NUMBER_COLUMNS = ["logprob", "check", "abs_error", "total_bias", "new_tokens", "n_object", "n_background", "n_clutter"]


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def fmt(self, scale: float = 100, digits: int = 1) -> str:
        return f"{self.value * scale:.{digits}f} [{self.low * scale:.{digits}f}, {self.high * scale:.{digits}f}]"


def has_rows(folder: Path, pattern: str = "chunk_*.csv") -> bool:
    return any(f.stat().st_size > 0 for f in folder.glob(pattern))


def load_rows(folder: Path, pattern: str = "chunk_*.csv") -> pd.DataFrame:
    """Join a stage's result files into one table with proper types (empty strings become missing values).

    Empty files mark chunks that had nothing to record and are skipped.
    """
    parts = [pd.DataFrame(files.read_csv(f)) for f in sorted(folder.glob(pattern)) if f.stat().st_size > 0]
    assert parts, f"no rows in {pattern} under {folder}"
    table = pd.concat(parts, ignore_index=True)
    for name in BOOLEAN_COLUMNS:
        if name in table:
            table[name] = table[name].map({"True": 1.0, "False": 0.0, "": np.nan})
    for name in NUMBER_COLUMNS:
        if name in table:
            table[name] = pd.to_numeric(table[name], errors="coerce")
    if "scene_id" in table:
        table["scene_id"] = table["scene_id"].astype(int)
    return table


def wide(table: pd.DataFrame) -> pd.DataFrame:
    """One row per picture; a column of exact match and a column `<condition>_lp` of log p per condition.

    unstack keeps conditions without answers (score-only rows, all missing) but, unlike pivot_table(dropna=False),
    never invents rows for combinations of scene, picture, version and split that do not exist.
    """
    key = ["scene_id", "image_id", "version", "split"]
    rows = table.drop_duplicates(key + ["condition"]).set_index(key + ["condition"])
    correct = rows["exact_match"].unstack("condition")
    logprob = rows["logprob"].unstack("condition").add_suffix("_lp")
    return correct.join(logprob).reset_index()


def draws(n_scenes: int, boot: int = PROTOCOL.boot, seed: int = PROTOCOL.seed) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_scenes, size=(boot, n_scenes))


def ratio(num: np.ndarray, den: np.ndarray, resamples: np.ndarray) -> Estimate:
    """sum(num) / sum(den) over scenes, with the 2.5 and 97.5 percentiles over resampled scenes."""
    with np.errstate(divide="ignore", invalid="ignore"):
        values = num[resamples].sum(1) / den[resamples].sum(1)
        estimate = num.sum() / den.sum()
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return Estimate(float(estimate), float(low), float(high))


def mcnemar(gain: int, loss: int) -> float:
    """Exact two-sided McNemar test on the discordant pictures."""
    return 1.0 if gain + loss == 0 else float(binomtest(gain, gain + loss, 0.5).pvalue)


class SceneSums:
    """Per-scene sums of per-picture values, for one set of pictures and one set of resamples."""

    def __init__(self, scene_ids: np.ndarray, boot: int = PROTOCOL.boot):
        self.scenes = np.unique(scene_ids)
        self.index = np.searchsorted(self.scenes, scene_ids)
        self.resamples = draws(len(self.scenes), boot)

    def __call__(self, values) -> np.ndarray:
        return np.bincount(self.index, weights=np.asarray(values, dtype=float), minlength=len(self.scenes))

    def ratio(self, num, den) -> Estimate:
        return ratio(self(num), self(den), self.resamples)


@dataclass(frozen=True)
class Comparison:
    run: str
    pictures: int
    scenes: int
    accuracy: Estimate
    minus_base: Estimate
    logp_minus_base: Estimate
    mcnemar_p: float
    share: Estimate | None


def compare(frame: pd.DataFrame, runs: Sequence[str], base: str, top: str | None = None) -> list[Comparison]:
    """Accuracy and log p of each run against a base run; with `top`, the share of the gap top - base it closes."""
    sums = SceneSums(frame["scene_id"].to_numpy())
    ones = np.ones(len(frame))
    a = frame[base].to_numpy(float)
    out = []
    for run in runs:
        x = frame[run].to_numpy(float)
        share = None
        if top is not None:
            d = frame[top].to_numpy(float)
            share = sums.ratio(x - a, d - a) if (d - a).sum() != 0 else Estimate(np.nan, np.nan, np.nan)
        out.append(Comparison(
            run=run, pictures=len(frame), scenes=len(sums.scenes), accuracy=sums.ratio(x, ones),
            minus_base=sums.ratio(x - a, ones),
            logp_minus_base=sums.ratio(frame[f"{run}_lp"].to_numpy(float) - frame[f"{base}_lp"].to_numpy(float), ones),
            mcnemar_p=mcnemar(int(((x == 1) & (a == 0)).sum()), int(((x == 0) & (a == 1)).sum())), share=share,
        ))
    return out


def markdown(rows: Sequence[Comparison], base_label: str) -> list[str]:
    share = any(r.share is not None for r in rows)
    head = f"| run | accuracy % | minus {base_label} (points) | McNemar p | log p minus {base_label} (nats) |"
    lines = [head + (" share of the gap % |" if share else ""), "|---|---|---|---|---|" + ("---|" if share else "")]
    for r in rows:
        line = f"| {r.run} | {r.accuracy.fmt()} | {r.minus_base.fmt()} | {r.mcnemar_p:.2g} | {r.logp_minus_base.fmt(1, 2)} |"
        if share:
            line += f" {r.share.fmt()} |" if r.share is not None else " |"
        lines.append(line)
    return lines


def flat(rows: Sequence[Comparison], **extra) -> list[dict]:
    out = []
    for r in rows:
        record = {**extra, "run": r.run, "pictures": r.pictures, "scenes": r.scenes, "mcnemar_p": r.mcnemar_p}
        for name in ["accuracy", "minus_base", "logp_minus_base", "share"]:
            value = getattr(r, name)
            if value is not None:
                record.update({name: value.value, f"{name}_low": value.low, f"{name}_high": value.high})
        out.append(record)
    return out
