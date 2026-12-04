import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import TINY
from untangle_qwen8b.data import dataset
from untangle_qwen8b.data.squares import square_masks
from untangle_qwen8b.editors.base import CleanSwap, Nothing, Oracle
from untangle_qwen8b.model import engine, load
from untangle_qwen8b.model.hooks import Capture, EditHook, RowPlan
from untangle_qwen8b.model.prompt import batch_inputs, continuation, image_positions, prompt_text
from untangle_qwen8b.settings import GRID, PROTOCOL

pytestmark = pytest.mark.network

EDIT_LAYER = 3


@pytest.fixture(scope="module")
def scene(tiny, synthetic_data):
    model, processor = tiny
    root, spec = synthetic_data
    first = dataset.load_scenes(spec, root)[0]
    everything = first.pictures[-1]
    clean = dataset.load_image(first.clean, spec, root)
    cluttered = dataset.load_image(everything, spec, root)
    return SimpleNamespace(
        clean=clean, cluttered=cluttered, masks=square_masks(clean, cluttered, everything.objects),
        prompt=prompt_text(processor, first.clean.question, spec.prefill),
        gold=continuation(processor, first.clean.answer, spec.prefill),
    )


def rows_for(scene, plans):
    """Row 0 is the clean picture and every other row the cluttered one, as in the stages."""
    return [scene.clean] + [scene.cluttered] * (len(plans) - 1)


def run_inputs(tiny, scene, plans):
    model, processor = tiny
    inputs = batch_inputs(processor, scene.prompt, rows_for(scene, plans), model.device)
    return inputs, image_positions(model, inputs["input_ids"])


def test_image_token_t_covers_square_t(tiny):
    _, processor = tiny
    clean = np.full((512, 512, 3), 255, np.uint8)
    for y, x in [(300, 200), (17, 500), (511, 0)]:
        changed = clean.copy()
        changed[y, x] = 0
        pixels = processor.image_processor(images=[Image.fromarray(clean), Image.fromarray(changed)], return_tensors="pt")["pixel_values"]
        per_image = len(pixels) // 2
        patches = torch.nonzero((pixels[:per_image] != pixels[per_image:]).any(-1)).flatten()
        # four 16 px patches merge into one image token
        assert set((patches // 4).tolist()) == {(y // 32) * GRID + x // 32}


def test_prompt_puts_the_picture_before_the_question(tiny, scene):
    model, processor = tiny
    assert scene.prompt.endswith("apple:")
    assert scene.prompt.index("<|vision_start|>") < scene.prompt.index("How many")
    inputs, positions = run_inputs(tiny, scene, [None, None])
    assert len(positions) == 256 and int(positions[0]) > 0


def test_loader_checks_the_model_shape(tiny_dir):
    with pytest.raises(AssertionError, match="width"):
        load.load(dataclasses.replace(TINY, width=65), tiny_dir)


def test_plans_are_validated():
    with pytest.raises(AssertionError, match="needs a layer"):
        RowPlan(source=1, editor=Nothing())
    with pytest.raises(AssertionError, match="not a plain row"):
        EditHook(None, torch.arange(3), [None, RowPlan(0), RowPlan(1)])


def all_kinds_of_rows(scene):
    return [
        None,  # 0 plain clean
        None,  # 1 plain cluttered
        RowPlan(1),  # 2 A: cluttered notes at every layer
        RowPlan(0),  # 3 D: clean notes at every layer
        RowPlan(1, Nothing(), EDIT_LAYER),  # 4 nothing removed
        RowPlan(1, Oracle(), EDIT_LAYER),  # 5 oracle
        RowPlan(1, CleanSwap(scene.masks.untouched), 2),  # 6 untouched squares clean at layer 2 only
        RowPlan(1, CleanSwap(np.ones(256, bool)), 4),  # 7 all squares clean at layer 4 only
    ]


def test_engine_matches_a_full_forward_pass_and_plain_generate(tiny, scene):
    model, processor = tiny
    plans = all_kinds_of_rows(scene)
    inputs, positions = run_inputs(tiny, scene, plans)
    answered = engine.answer(model, processor, inputs, positions, plans, scene.gold)
    gap = engine.engine_gap(model, inputs, positions, plans, scene.gold, answered)
    assert gap.answers_equal and gap.greedy_gold_equal
    assert gap.max_gap <= PROTOCOL.engine_cpu_gap, gap
    assert len(answered.texts) == len(plans) and all(0 < n <= 64 for n in answered.new_tokens)


def test_identity_rows_equal_their_plain_rows(tiny, scene):
    model, processor = tiny
    plans = all_kinds_of_rows(scene)
    inputs, positions = run_inputs(tiny, scene, plans)
    answered = engine.answer(model, processor, inputs, positions, plans, scene.gold)
    logits = answered.logits
    for row, plain in [(2, 1), (3, 0), (4, 1)]:
        assert float((logits[row] - logits[plain]).abs().max()) <= PROTOCOL.engine_cpu_gap
        assert answered.texts[row] == answered.texts[plain]
    # the clean picture and the cluttered one differ, so the identity checks are not trivially true
    assert float((logits[0] - logits[1]).abs().max()) > 1e-3


def test_edit_reads_the_source_notes_and_acts_at_its_layer(tiny, scene):
    model, _ = tiny
    plans = [None, None, RowPlan(1, Oracle(), EDIT_LAYER)]
    inputs, positions = run_inputs(tiny, scene, plans)
    # entered first, so it records the notes before the edit hook changes them
    with Capture(model, positions, [EDIT_LAYER, EDIT_LAYER + 1]) as capture, EditHook(model, positions, plans, keep=[2]) as hook, torch.no_grad():
        model(**inputs)
    notes, clean, out = hook.kept[2]
    assert torch.equal(notes, capture.notes[EDIT_LAYER][1])
    assert torch.equal(clean, capture.notes[EDIT_LAYER][0])
    assert torch.equal(out, clean)
    assert capture.notes[EDIT_LAYER].shape == (3, 256, TINY.width)
    # the edit carries into the next layer: the oracle row is no longer the cluttered row
    after = capture.notes[EDIT_LAYER + 1]
    assert not torch.allclose(after[2], after[1])


def test_clean_swap_changes_only_its_squares():
    notes = torch.zeros(256, 4)
    clean = torch.ones(256, 4)
    squares = np.zeros(256, bool)
    squares[[3, 77]] = True
    out = CleanSwap(squares)(notes, clean)
    assert out[[3, 77]].eq(1).all() and out.sum() == 8
