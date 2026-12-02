"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file tests/test_core.py); adapted for PROMETHEAN-full."""
import ast, pathlib
import numpy as np
import pytest
from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal, mutual_knn
from promethean.core.nn import MLP, xent
from promethean.core import backprop
from promethean.dust.nodepert import ForwardOnlyTrainer
from promethean.platograft.graft import PlatoGraft, knn_adjacency
from promethean.morphogenesis.structural import grow, prune, remove_units
from promethean.compression.export import export_int8, load_int8, infer

rng = np.random.default_rng(0)


def test_orthogonal_and_scale_recovery():
    X = rng.standard_normal((300, 8))
    Q = random_orthogonal(8, rng)
    Y = 2.5 * X @ Q + 3.0
    m = ProcrustesMap.fit(X, Y, k=8)
    assert np.allclose(m(X), Y, atol=1e-6)
    assert abs(m.s - 2.5) < 1e-6


def test_different_dims_use_pca_not_padding():
    X = rng.standard_normal((200, 10)); Y = X[:, :6] @ random_orthogonal(6, rng)
    m = ProcrustesMap.fit(X, Y, k=6)
    assert m.R.shape == (6, 6)
    with pytest.raises(ValueError):
        ProcrustesMap.fit(X, Y, k=8)


def test_rank_deficient_ok():
    X = rng.standard_normal((100, 3)) @ rng.standard_normal((3, 8))
    m = ProcrustesMap.fit(X, X, k=8)
    assert np.isfinite(m(X)).all()
    assert np.allclose(m.R @ m.R.T, np.eye(8), atol=1e-6)


def test_heldout_anchor_generalisation_and_cache_invalidation():
    X = rng.standard_normal((400, 6)); Q = random_orthogonal(6, rng); Y = X @ Q
    m = ProcrustesMap.fit(X[:200], Y[:200], k=6, topology_signature="6x6")
    assert np.allclose(m(X[200:]), Y[200:], atol=1e-6)
    assert m.is_valid_for("6x6") and not m.is_valid_for("6x7")


def test_shuffled_anchors_break_alignment():
    X = rng.standard_normal((300, 6)); Y = X @ random_orthogonal(6, rng)
    m = ProcrustesMap.fit(X, Y[rng.permutation(300)], k=6)
    assert np.mean((m(X) - Y) ** 2) > 0.5
    assert mutual_knn(X, Y) > 0.99


def _toy():
    X = rng.standard_normal((256, 5)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def test_dust_estimator_agrees_with_exact_gradient():
    X, y = _toy()
    m = MLP([5, 8, 2], np.random.default_rng(1))
    exact = backprop.grads(m, X, y)  # diagnostic only
    tr = ForwardOnlyTrainer(m, lambda o, c: xent(o, c, reduce=False), sigma=1e-3, n_pert=400,
                            rng=np.random.default_rng(2))
    est = tr.estimate(X, y)
    for li in range(2):
        a, b = est[li][0].ravel(), exact[li][0].ravel()
        assert np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.8


def test_strict_forward_only_training_learns_and_audits():
    X, y = _toy()
    m = MLP([5, 16, 2], np.random.default_rng(3))
    l0 = xent(m.forward(X), y)
    tr = ForwardOnlyTrainer(m, lambda o, c: xent(o, c, reduce=False), lr=0.02, rng=np.random.default_rng(4))
    for _ in range(150):
        tr.step(X, y)
    assert xent(m.forward(X), y) < 0.5 * l0
    assert tr.backward_evals == 0 and len(tr.audit) == 300


def test_forward_only_modules_never_import_backprop_or_autograd():
    src = pathlib.Path(__file__).parents[1] / "src" / "promethean"
    for f in ["dust/nodepert.py", "dust/reference.py", "platograft/graft.py", "alignment/procrustes.py", "morphogenesis/structural.py", "compression/export.py", "core/nn.py", "plasticity/rules.py", "recursion/region.py"]:
        names = {n.module or "" for n in ast.walk(ast.parse((src / f).read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom)}
        names |= {a.name for n in ast.walk(ast.parse((src / f).read_text(encoding="utf-8"))) if isinstance(n, ast.Import) for a in n.names}
        assert not any(k in s for s in names for k in ("backprop", "torch", "jax", "autograd")), f


def test_frozen_layers_untouched():
    X, y = _toy()
    m = MLP([5, 8, 2], np.random.default_rng(5)); W0 = m.layers[0][0].copy()
    tr = ForwardOnlyTrainer(m, lambda o, c: xent(o, c, reduce=False), trainable=[1])
    for _ in range(5):
        tr.step(X, y)
    assert np.array_equal(W0, m.layers[0][0])


def test_pulse_is_bounded():
    X = rng.standard_normal((50, 6)); m = ProcrustesMap.fit(X, X, k=6)
    A = knn_adjacency(rng.standard_normal((4, 6)), k=2)
    g = PlatoGraft(m, pulse_steps=200, pulse_alpha=0.9, adjacency=A)
    out = g(X)
    assert np.isfinite(out).all() and np.abs(out).max() < 20 * np.abs(X).max()


def test_growth_preserves_function_and_rollback():
    X, _ = _toy(); m = MLP([5, 8, 2], np.random.default_rng(6)); ref = m.forward(X)
    g = grow(m.copy(), 0, 4, rng, scale=0.0)
    assert np.allclose(g.forward(X), ref) and g.sizes == [5, 12, 2]
    r = remove_units(g, 0, range(8))
    assert np.allclose(r.forward(X), ref)


@pytest.mark.parametrize("method", ["magnitude", "random", "activation", "representation"])
def test_pruning_valid_graph(method):
    X, _ = _toy(); m = MLP([5, 10, 2], np.random.default_rng(7))
    p = prune(m, X, 0, 0.3, method, rng)
    assert p.sizes == [5, 7, 2] and np.isfinite(p.forward(X)).all()


def test_int8_export_roundtrip(tmp_path):
    X, _ = _toy(); m = MLP([5, 16, 2], np.random.default_rng(8))
    info = export_int8(m, tmp_path / "m.npz")
    out = infer(load_int8(tmp_path / "m.npz"), X)
    assert info["bytes"] == (tmp_path / "m.npz").stat().st_size
    assert np.max(np.abs(out - m.forward(X))) < 0.05 * np.abs(m.forward(X)).max() + 1e-3
