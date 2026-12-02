"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file tests/test_dust_ref.py); adapted for PROMETHEAN-full."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from promethean.core.nn import MLP, xent, softmax
from promethean.dust.reference import DustTrainer

LF = lambda o, c: xent(o, c, reduce=False)


def _setup():
    rng = np.random.default_rng(0)
    m = MLP([20, 10], rng)
    x = rng.standard_normal((64, 20)); y = rng.integers(0, 10, 64)
    exact = x.T @ (softmax(m.forward(x)) - np.eye(10)[y]) / 64   # diagnostic only
    return m, x, y, exact


def test_dust_estimator_agrees_with_exact_gradient():
    m, x, y, exact = _setup()
    g = DustTrainer(m, LF, K=1024, nrep=16, rng=np.random.default_rng(1)).estimate(x, y)[0][0]
    cos = (g * exact).sum() / np.linalg.norm(g) / np.linalg.norm(exact)
    assert cos > 0.95
    # chunk-mean baseline shrinks the expectation by (1 - 1/nrep)
    assert 0.85 < np.linalg.norm(g) / np.linalg.norm(exact) < 1.05


def test_dust_strict_forward_only_and_audit():
    m, x, y, _ = _setup()
    tr = DustTrainer(m, LF, K=16, nrep=16, lr=0.05, rng=np.random.default_rng(2))
    l0 = LF(m.forward(x), y).mean()
    for _ in range(50):
        tr.step(x, y)
    assert tr.backward_evals == 0 and len(tr.audit) == 50
    assert LF(m.forward(x), y).mean() < l0


def test_population_must_be_multiple_of_nrep():
    m, *_ = _setup()
    try:
        DustTrainer(m, LF, K=10, nrep=16)
    except AssertionError:
        return
    raise AssertionError("expected failure")


def test_published_procrustes_recovers_rotation_and_scale():
    from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal
    rng = np.random.default_rng(5)
    ZA = rng.standard_normal((400, 12)) * np.linspace(1, 3, 12)
    R = random_orthogonal(12, rng)
    ZB = 2.5 * ZA @ R + 7.0
    mp = ProcrustesMap.fit_published(ZA, ZB)
    assert np.allclose(mp(ZA), ZB, atol=1e-8) and abs(mp.s - 2.5) < 1e-8
    # unequal widths: semi-orthogonal, no padding
    mp2 = ProcrustesMap.fit_published(ZA, ZB[:, :8])
    assert mp2.R.shape == (12, 8) and np.allclose(mp2.R.T @ mp2.R, np.eye(8), atol=1e-8)
