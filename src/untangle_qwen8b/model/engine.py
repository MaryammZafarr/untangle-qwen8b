"""The shared-cache engine: answer a batch and score the correct answer with one pass over the prompt.

Part 1 and the team's Part 2 run the prompt through the model twice per batch: once inside `generate`, and once more
with the correct answer appended to score it. Here the answer comes from Hugging Face's own `generate`, with the
edit hook active, so answering is unchanged. The correct answer is then scored from the same cache:
  - log p of its first token comes from the raw logits of the first generation step;
  - the cache is cropped back to the prompt and the rest of the answer is fed once, with the hook off.
README note 4 fixes how closely this must match a full forward pass; `score_only` is that full pass.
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


def _prompt_positions(model, inputs: BatchFeature) -> torch.Tensor:
    """The (4, rows, prompt length) position ids `generate` builds: text positions, then the three M-RoPE axes."""
    mask = inputs["attention_mask"]
    text = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
    vision, _ = model.model.get_rope_index(inputs["input_ids"], mm_token_type_ids=inputs["mm_token_type_ids"],
                                           image_grid_thw=inputs["image_grid_thw"], attention_mask=mask)
    return torch.cat([text[None], vision.to(text.device)], dim=0)


def _answer_logits_from_cache(model, inputs: BatchFeature, cache, tokens: Sequence[int]) -> torch.Tensor:
    """Feed the given answer tokens after the cached prompt and return their next-token logits."""
    rows, length = inputs["input_ids"].shape
    device = inputs["input_ids"].device
    ids = torch.tensor(tokens, device=device).expand(rows, -1)
    # the same rule generate uses for every new token: one past the last position, on all four axes
    steps = torch.arange(1, len(tokens) + 1, device=device).view(1, 1, -1)
    positions = _prompt_positions(model, inputs)[..., -1:] + steps
    mask = torch.ones(rows, length + len(tokens), dtype=inputs["attention_mask"].dtype, device=device)
    out = model(input_ids=ids, attention_mask=mask, position_ids=positions, past_key_values=cache, use_cache=True)
    return out.logits.float()


def answer(model, processor, inputs: BatchFeature, positions: torch.Tensor, plans: Sequence[RowPlan | None],
           continuation: Sequence[int], keep: Iterable[int] = ()) -> Answered:
    """Greedy answers for every row with the plans applied, and teacher-forced scores of the correct answer."""
    length = inputs["input_ids"].shape[1]
    hook = EditHook(model, positions, plans, keep)
    with hook, torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             return_dict_in_generate=True, output_logits=True)
        hook.active = False
        first = out.logits[0].float()[:, None]
        if len(continuation) > 1:
            cache = out.past_key_values
            extra = cache.get_seq_length() - length
            if extra:
                cache.crop(-extra)
            assert cache.get_seq_length() == length, "the cache must hold exactly the prompt before scoring"
            rest = _answer_logits_from_cache(model, inputs, cache, continuation[:-1])
            logits = torch.cat([first, rest.to(first.device)], dim=1)
        else:
            logits = first
    logprob, greedy_gold = _score(logits, continuation)
    generated = out.sequences[:, length:]
    return Answered(
        logprob=logprob, greedy_gold=greedy_gold, logits=logits,
        texts=processor.batch_decode(generated, skip_special_tokens=True),
        new_tokens=_new_tokens(generated, _end_ids(model)), sequences=out.sequences, kept=hook.kept,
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

    def passes(self, max_gap: float, mean_gap: float) -> bool:
        return self.answers_equal and self.greedy_gold_equal and self.max_gap <= max_gap and self.mean_gap <= mean_gap


def engine_gap(model, inputs: BatchFeature, positions: torch.Tensor, plans: Sequence[RowPlan | None],
               continuation: Sequence[int], answered: Answered) -> EngineGap:
    """How far the engine's scores and answers are from a full forward pass and a plain generate (README note 4)."""
    full = score_only(model, inputs, positions, plans, continuation)
    gaps = torch.tensor(answered.logprob) - torch.tensor(full.logprob)
    reference = plain_generate(model, inputs, positions, plans)
    return EngineGap(
        max_gap=float(gaps.abs().max()), mean_gap=float(gaps.abs().mean()),
        greedy_gold_equal=answered.greedy_gold == full.greedy_gold,
        answers_equal=bool(torch.equal(reference.cpu(), answered.sequences.cpu())),
    )
