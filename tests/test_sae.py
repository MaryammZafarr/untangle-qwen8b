import pytest
import torch

from test_editors import WIDTH, make_pairs
from untangle_qwen8b.data import dataset
from untangle_qwen8b.editors import sae as autoencoder
from untangle_qwen8b.editors.pairs import leak_loss, normaliser
from untangle_qwen8b.editors.sae import SAE, Setting, SharedSAE, SlotEdit, batch_loss, clutter_slots, grid
from untangle_qwen8b.model import engine
from untangle_qwen8b.model.attribution import attribution
from untangle_qwen8b.model.hooks import RowPlan
from untangle_qwen8b.model.prompt import batch_inputs, continuation, image_positions, prompt_text
from untangle_qwen8b.settings import OBJECTS

# the task block must hold more slots than the protocol's k = 32
TASK, CLUTTER = 48, 6


def small_sae(seed: int = 0) -> SAE:
    torch.manual_seed(seed)
    return SAE(WIDTH, TASK, CLUTTER, k=4)


def test_codes_keep_k_task_slots_and_a_non_negative_clutter_block():
    sae = small_sae()
    task, clutter, pre = sae.codes(torch.randn(50, WIDTH))
    assert ((task > 0).sum(-1) <= 4).all() and (task >= 0).all() and (clutter >= 0).all()
    assert task.shape == (50, TASK) and clutter.shape == (50, CLUTTER) and pre.shape == (50, TASK + CLUTTER)


def test_slot_edit_semantics():
    sae = small_sae()
    shared = SharedSAE(sae, torch.zeros(WIDTH), 2.0)
    h = torch.randn(30, WIDTH)
    every = list(clutter_slots(sae))
    assert torch.equal(SlotEdit(shared, [], 0.0).delta(h), torch.zeros_like(h))
    assert torch.equal(SlotEdit(shared, every, 1.0).delta(h), torch.zeros_like(h))
    _, clutter, _ = sae.codes(h * 2.0)
    full = SlotEdit(shared, every, 0.0).delta(h)
    assert torch.allclose(full, sae.clutter_out(clutter) / 2.0, atol=1e-6)
    assert torch.allclose(SlotEdit(shared, every, 0.5).delta(h), full / 2, atol=1e-6)
    assert torch.allclose(SlotEdit(shared, every, -0.5).delta(h), 1.5 * full, atol=1e-6)


def test_a_clean_pair_asks_the_clutter_block_for_nothing_and_has_no_invariance_cost():
    sae = small_sae()
    x = torch.randn(10, WIDTH)
    w = torch.ones(10)
    dead = torch.zeros(TASK, dtype=torch.bool)
    loss, _ = batch_loss(sae, x, x.clone(), w, l1=0.0, lam_inv=5.0, dead=dead)
    task, clutter, _ = sae.codes(x)
    expected = ((x - sae.task_out(task)).pow(2).sum(-1) + sae.clutter_out(clutter).pow(2).sum(-1)) / WIDTH
    assert loss.item() == pytest.approx(expected.mean().item(), rel=1e-5)


def test_training_keeps_unit_columns_and_lowers_the_leak_loss():
    train, val = make_pairs(seed=0), make_pairs(seed=1)
    weights = torch.ones(3)
    mean, scale = normaliser(train)
    setting = Setting("part6_0.001", TASK, CLUTTER, 1e-3)
    untrained, _, _ = autoencoder.train(train, weights, None, mean, scale, setting, epochs=0)
    before, _ = leak_loss(SlotEdit(SharedSAE(untrained, mean, scale), clutter_slots(untrained), 0.0).delta, val, weights, scale)
    sae, epochs, history = autoencoder.train(train, weights, val, mean, scale, setting)
    after, _ = leak_loss(SlotEdit(SharedSAE(sae, mean, scale), clutter_slots(sae), 0.0).delta, val, weights, scale)
    assert after < before and epochs >= 1 and min(history) == pytest.approx(after, rel=1e-5)
    assert torch.allclose(sae.decoder.norm(dim=0), torch.ones(TASK + CLUTTER), atol=1e-5)


def test_saved_autoencoders_load_back(tmp_path):
    sae = small_sae()
    setting = Setting("part6_0.001", TASK, CLUTTER, 1e-3)
    torch.save(autoencoder.state(sae, torch.ones(WIDTH), 1.5, setting, 3), tmp_path / "sae.pt")
    again, saved = autoencoder.load(tmp_path / "sae.pt")
    h = torch.randn(4, WIDTH)
    assert saved["scale"] == 1.5 and saved["epochs"] == 3 and saved["setting"]["clutter"] == CLUTTER
    assert all(torch.equal(a, b) for a, b in zip(again.codes(h), sae.codes(h)))


def test_the_grid_is_six_partitioned_and_two_plain_settings():
    names = [s.name for s in grid(6144, (6144, 12288))]
    assert len(names) == 8 and sum(n.startswith("part") for n in names) == 6
    assert names[-2:] == ["plain6144", "plain12288"]


@pytest.mark.network
def test_attribution_matches_a_finite_difference(tiny, synthetic_data):
    model, processor = tiny
    root, spec = synthetic_data
    scene = dataset.load_scenes(spec, root)[0]
    picture = scene.pictures[-1]
    image = dataset.load_image(picture, spec, root)
    prompt = prompt_text(processor, scene.clean.question, OBJECTS.prefill)
    gold = continuation(processor, scene.clean.answer, OBJECTS.prefill)
    torch.manual_seed(1)
    shared = SharedSAE(SAE(64, 96, 16), torch.zeros(64), 1.0)
    inputs = batch_inputs(processor, prompt, [image], model.device)
    positions = image_positions(model, inputs["input_ids"])
    gains, _, finite = attribution(model, inputs, positions, gold, {3: shared})
    assert finite and gains[3].shape == (16,)
    slot = int(gains[3].abs().argmax())
    epsilon = 0.05
    plans = [None, RowPlan(0, SlotEdit(shared, [96 + slot], 1 - epsilon), 3)]
    inputs2 = batch_inputs(processor, prompt, [image, image], model.device)
    scored = engine.score_only(model, inputs2, image_positions(model, inputs2["input_ids"]), plans, gold)
    change = scored.logprob[1] - scored.logprob[0]
    assert change == pytest.approx(epsilon * float(gains[3][slot]), rel=0.1)
