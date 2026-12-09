"""The answering engine: answer a batch with `generate` and score the correct answer with a full forward pass.

As in Part 1 and the team's Part 2, the prompt goes through the model twice per batch: once inside Hugging Face's own
`generate`, with the edit hook active, for the answers; and once more with the correct answer appended and the same
edits, for its log p (`score_only`). README note 4 first scored from the generation cache instead; on the real model
in float16 that moved log p by whole float16 steps of the logits (1/32 nats), past the note's limits, so the note's
fallback applies (README change log, 2026-12-09). The engine check now confirms that the answers equal a plain
`generate` and that a second full pass gives the same log p.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch
from transformers import BatchFeature

from untangle_qwen8b.model.hooks import EditHook, RowPlan
from untangle_qwen8b.settings import MAX_NEW_TOKENS


@dataclass
class Scored:
    """Teacher-forced scores of the correct answer for every row of a batch."""

    logprob: list[float]
    greedy_gold: list[bool]
    # float32 logits at the positions that predict the correct answer, shape (rows, answer tokens, vocabulary)
    logits: torch.Tensor


@dataclass
class Answered(Scored):
    texts: list[str] = field(default_factory=list)
    new_tokens: list[int] = field(default_factory=list)
    sequences: torch.Tensor | None = None
    kept: dict = field(default_factory=dict)


def _score(logits: torch.Tensor, continuation: Sequence[int]) -> tuple[list[float], list[bool]]:
    gold = torch.tensor(continuation, device=logits.device)
    logp = torch.log_softmax(logits, dim=-1).gather(-1, gold.view(1, -1, 1).expand(len(logits), -1, 1)).squeeze(-1)
    return logp.sum(-1).tolist(), (logits.argmax(-1) == gold).all(-1).tolist()


def _end_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def _new_tokens(generated: torch.Tensor, end_ids: set[int]) -> list[int]:
    """Tokens each row generated, up to and including its first end token."""
    out = []
    for row in generated.tolist():
        ends = [i for i, t in enumerate(row) if t in end_ids]
        out.append(ends[0] + 1 if ends else len(row))
    return out


def answer(model, processor, inputs: BatchFeature, positions: torch.Tensor, plans: Sequence[RowPlan | None],
           continuation: Sequence[int], keep: Iterable[int] = ()) -> Answered:
    """Greedy answers for every row with the plans applied, and teacher-forced scores of the correct answer."""
    length = inputs["input_ids"].shape[1]
    hook = EditHook(model, positions, plans, keep)
    with hook, torch.no_grad():
        sequences = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    scored = score_only(model, inputs, positions, plans, continuation)
    generated = sequences[:, length:]
    return Answered(
        logprob=scored.logprob, greedy_gold=scored.greedy_gold, logits=scored.logits,
        texts=processor.batch_decode(generated, skip_special_tokens=True),
        new_tokens=_new_tokens(generated, _end_ids(model)), sequences=sequences, kept=hook.kept,
    )


def with_answer(inputs: BatchFeature, continuation: Sequence[int]) -> dict:
    """The batch inputs with the correct answer appended to every row."""
    rows = inputs["input_ids"].shape[0]
    device = inputs["input_ids"].device
    tail = torch.tensor(continuation, device=device).expand(rows, -1)
    out = dict(inputs)
    out["input_ids"] = torch.cat([inputs["input_ids"], tail], dim=1)
    out["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(tail, dtype=inputs["attention_mask"].dtype)], dim=1)
    out["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(tail, dtype=inputs["mm_token_type_ids"].dtype)], dim=1)
    return out


def score_only(model, inputs: BatchFeature, positions: torch.Tensor, plans: Sequence[RowPlan | None],
               continuation: Sequence[int]) -> Scored:
    """One full forward pass over prompt plus correct answer with the plans applied (no answer is generated)."""
    with EditHook(model, positions, plans), torch.no_grad():
        logits = model(**with_answer(inputs, continuation), use_cache=False, logits_to_keep=len(continuation) + 1).logits
    logits = logits[:, :-1].float()
    logprob, greedy_gold = _score(logits, continuation)
    return Scored(logprob=logprob, greedy_gold=greedy_gold, logits=logits)


def plain_generate(model, inputs: BatchFeature, positions: torch.Tensor, plans: Sequence[RowPlan | None]) -> torch.Tensor:
    """`generate` with nothing but the plans: the reference the engine's answers must equal exactly."""
    with EditHook(model, positions, plans), torch.no_grad():
        return model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)


@dataclass(frozen=True)
class EngineGap:
    max_gap: float
    mean_gap: float
    greedy_gold_equal: bool
    answers_equal: bool
    # rows behind mean_gap, so a run's mean is taken over all rows (README note 4)
    rows: int

    def passes(self, max_gap: float, mean_gap: float) -> bool:
        return self.answers_equal and self.greedy_gold_equal and self.max_gap <= max_gap and self.mean_gap <= mean_gap


def engine_gap(model, inputs: BatchFeature, positions: torch.Tensor, plans: Sequence[RowPlan | None],
               continuation: Sequence[int], answered: Answered) -> EngineGap:
    """How far the engine's scores and answers are from a second full forward pass and a plain generate (README note 4)."""
    full = score_only(model, inputs, positions, plans, continuation)
    gaps = torch.tensor(answered.logprob) - torch.tensor(full.logprob)
    reference = plain_generate(model, inputs, positions, plans)
    return EngineGap(
        max_gap=float(gaps.abs().max()), mean_gap=float(gaps.abs().mean()),
        greedy_gold_equal=answered.greedy_gold == full.greedy_gold,
        answers_equal=bool(torch.equal(reference.cpu(), answered.sequences.cpu())),
        rows=len(gaps),
    )
