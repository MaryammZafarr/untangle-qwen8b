"""The Study 3 prompt and the batch inputs built from it.

Study 3 and Part 1 put the picture before the question, switch thinking off, append the first word of the answer
format (the prefill, "apple:") after the generation prompt, and answer greedily with at most 64 new tokens. Because
the picture comes first, the image tokens cannot see the question under causal attention, so any edit to them is
question-free.
"""

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import BatchFeature

from untangle_qwen8b.settings import GRID, TOKENS

END_OF_TURN = "<|im_end|>"


def prompt_text(processor, question: str, prefill: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefill


def continuation(processor, answer: str, prefill: str) -> list[int]:
    """Token ids of the correct answer after the prefill, ending with the end-of-turn token."""
    assert answer.startswith(prefill), f"answer {answer!r} does not start with the prefill {prefill!r}"
    ids = processor.tokenizer(answer[len(prefill):], add_special_tokens=False).input_ids
    return ids + [processor.tokenizer.convert_tokens_to_ids(END_OF_TURN)]


def batch_inputs(processor, prompt: str, pictures: Sequence[np.ndarray], device: torch.device | str) -> BatchFeature:
    """One row per picture, every row with the same prompt, so every row has the same tokens."""
    images = [Image.fromarray(p) for p in pictures]
    inputs = processor(text=[prompt] * len(images), images=images, return_tensors="pt", add_special_tokens=False)
    grid = inputs["image_grid_thw"].tolist()
    assert grid == [[1, 2 * GRID, 2 * GRID]] * len(images), f"the processor resized the picture: {grid}"
    return inputs.to(device)


def image_positions(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Positions of the 256 image tokens: one block, the same in every row."""
    assert (input_ids == input_ids[0]).all(), "every row of a batch must have the same tokens"
    positions = torch.nonzero(input_ids[0] == model.config.image_token_id).flatten()
    assert len(positions) == TOKENS, f"expected {TOKENS} image tokens, found {len(positions)}"
    assert int(positions[-1] - positions[0]) == TOKENS - 1, "the image tokens must form one block"
    return positions
