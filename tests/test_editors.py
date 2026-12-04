import numpy as np
import pytest
import torch

from untangle_qwen8b.editors import store
from untangle_qwen8b.editors.base import NormMatchedRandom
from untangle_qwen8b.editors.linear import Ablate, fit_ablate, fit_ridge
from untangle_qwen8b.editors.mlp import fit_mlp
from untangle_qwen8b.editors.pairs import Pairs, leak_loss, normaliser, type_weights

WIDTH = 8


def make_pairs(scenes: int = 6, seed: int = 0, leak=None) -> Pairs:
    """Random clean notes; each cluttered version adds a leak (by default a fixed linear map of the clean notes)."""
    g = torch.Generator().manual_seed(seed)
    clean = torch.randn(scenes, 1, 256, WIDTH, generator=g) + 2.0
    leak = leak or (lambda c, v: 0.3 * v * c.roll(1, dims=-1) + 0.1 * v)
    h = torch.cat([clean] + [clean + leak(clean, v) for v in range(1, 5)], dim=1)
    types = torch.randint(0, 3, (scenes, 5, 256), generator=g)
    return Pairs(h.half(), types, np.arange(1, scenes + 1))


def test_pairs_read_the_clean_twin_without_copying():
    p = make_pairs()
    idx = torch.tensor([0, 256 + 3, 5 * 256 + 2 * 256 + 7, len(p) - 1])
    assert torch.equal(p.c(idx[1:2]), p.h[0, 0, 3:4].float())
    assert p.version(idx).tolist() == [0, 1, 2, 4] and len(p) == 6 * 5 * 256
    assert torch.equal(p.c(idx[:1]), p.x(idx[:1]))


def test_normaliser_brings_the_mean_centred_norm_to_sqrt_width():
    p = make_pairs()
    mean, scale = normaliser(p)
    x = p.h.view(-1, WIDTH).float()
    assert ((x - mean) * scale).norm(dim=-1).mean().item() == pytest.approx(WIDTH ** 0.5, rel=1e-4)


def test_type_weights_give_each_square_type_one_third_of_the_leak():
    p = make_pairs()
    weights = type_weights(p)
    x, c = p.h.view(-1, WIDTH).float(), p.c(torch.arange(len(p)))
    energy = torch.zeros(3).index_add_(0, p.types.view(-1), (x - c).pow(2).sum(-1))
    shares = weights * energy / (weights * energy).sum()
    assert torch.allclose(shares, torch.full((3,), 1 / 3), atol=1e-5)


def test_ridge_without_rank_limit_or_penalty_is_weighted_least_squares():
    p = make_pairs()
    weights = torch.ones(3)
    mean, scale = normaliser(p)
    editor = dict(fit_ridge(p, weights, mean, scale, ranks=(WIDTH,), strengths=(1e-12,)))[f"rank={WIDTH} strength=1e-12"]
    x_raw = p.h.view(-1, WIDTH).float()
    x = (x_raw - mean) * scale
    y = (x_raw - p.c(torch.arange(len(p)))) * scale
    design = torch.cat([x, torch.ones(len(x), 1)], 1).double()
    solution = torch.linalg.lstsq(design, y.double()).solution
    w, b = editor.tensors["weight"].double(), editor.tensors["bias"].double()
    assert torch.allclose(w, solution[:-1].T, atol=1e-4) and torch.allclose(b, solution[-1], atol=1e-4)


def test_ablation_moves_the_kept_directions_to_the_clean_mean_only():
    p = make_pairs()
    (_, editor), = fit_ablate(p, torch.ones(3), ks=(2,))
    u, m = editor.tensors["directions"], editor.tensors["clean_mean"]
    assert torch.allclose(u.T @ u, torch.eye(2), atol=1e-5)
    h = torch.randn(10, WIDTH)
    edited = h - editor.delta(h)
    assert torch.allclose((edited - m) @ u, torch.zeros(10, 2), atol=1e-5)
    outside = torch.eye(WIDTH) - u @ u.T
    assert torch.allclose(edited @ outside, h @ outside - (h - m) @ u @ u.T @ outside, atol=1e-5)


def test_mlp_starts_as_no_edit_and_learns_the_leak():
    train, val = make_pairs(seed=0), make_pairs(seed=1)
    weights = torch.ones(3)
    mean, scale = normaliser(train)
    untrained, _, _ = fit_mlp(train, weights, val, weights, mean, scale, epochs=0)
    h = train.h.view(-1, WIDTH)[:50].float()
    assert torch.equal(untrained.delta(h), torch.zeros_like(h))
    before, _ = leak_loss(untrained.delta, val, weights, scale)
    trained, epochs, history = fit_mlp(train, weights, val, weights, mean, scale)
    after, _ = leak_loss(trained.delta, val, weights, scale)
    assert after < before and epochs >= 1 and len(history) >= epochs and min(history) == pytest.approx(after, rel=1e-5)


def test_random_control_matches_the_size_of_its_editor_token_by_token():
    p = make_pairs()
    (_, base), = fit_ablate(p, torch.ones(3), ks=(2,))
    h = torch.randn(20, WIDTH)
    a, b, c = NormMatchedRandom(base, 7).delta(h), NormMatchedRandom(base, 7).delta(h), NormMatchedRandom(base, 8).delta(h)
    assert torch.allclose(a.norm(dim=-1), base.delta(h).norm(dim=-1), atol=1e-5)
    assert torch.equal(a, b) and not torch.allclose(a, c)


def test_saved_editors_load_back_identically(tmp_path):
    train, val = make_pairs(seed=0), make_pairs(seed=1)
    weights = torch.ones(3)
    mean, scale = normaliser(train)
    editors = [fit_ablate(train, weights, ks=(2,))[0][1], fit_ridge(train, weights, mean, scale, ranks=(4,), strengths=(0.01,))[0][1],
               fit_mlp(train, weights, val, weights, mean, scale, epochs=1)[0]]
    h = torch.randn(5, WIDTH)
    for i, editor in enumerate(editors):
        store.save(editor, tmp_path / f"e{i}.pt", setting="x")
        assert torch.allclose(store.load(tmp_path / f"e{i}.pt").delta(h), editor.delta(h), atol=1e-6)
    assert isinstance(store.load(tmp_path / "e0.pt"), Ablate)
