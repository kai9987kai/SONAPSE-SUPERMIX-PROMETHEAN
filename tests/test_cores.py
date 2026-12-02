"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file tests/test_cores.py); adapted for PROMETHEAN-full."""
import sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from promethean.connectome.graph import Connectome, Region
from promethean.plasticity.rules import oja, hebb, BCM, STDP, EligibilityRule, homeostatic_scale
from promethean.recursion.region import RecurrentRegion, bptt_grads, dust_grads, mse
from promethean.imagination.gridworld import GridWorld, DynaAgent, run_agent, evaluate


def _graph(rng):
    c = Connectome()
    c.add_region(Region("in", 8, "input", "linear"))
    c.add_region(Region("h", 16, "recurrent", "tanh"))
    c.add_region(Region("inh", 4, "dense", "relu"))
    c.add_region(Region("out", 3, "readout", "linear"))
    c.connect("in", "h", rng); c.connect("h", "h", rng, scale=0.1, delay=1)
    c.connect("h", "inh", rng, sign=1); c.connect("inh", "h", rng, sign=-1, delay=2)
    c.connect("h", "out", rng, density=0.5)
    return c


def test_graph_mutation_validity_rollback_and_serialization():
    rng = np.random.default_rng(0); c = _graph(rng)
    x = {"in": rng.standard_normal((5, 8))}
    y0 = c.run(x, 6)["out"]
    p0 = c.n_params()
    c.grow("h", 4, rng)
    assert c.regions["h"].size == 20 and c.n_params() > p0
    c.rollback()
    assert np.allclose(c.run(x, 6)["out"], y0)
    c.prune_units("h", np.arange(10)); c.prune_synapses(0.3); c.validate()
    with tempfile.TemporaryDirectory() as d:
        c.save(Path(d) / "g.npz"); c2 = Connectome.load(Path(d) / "g.npz")
    assert np.allclose(c.run(x, 6)["out"], c2.run(x, 6)["out"])


def test_inhibitory_edges_are_nonpositive_and_run_bounded():
    rng = np.random.default_rng(1); c = _graph(rng)
    e = [e for e in c.edges if e.sign == -1][0]
    assert (e.effective() <= 0).all()
    s = c.run({"in": 100 * rng.standard_normal((3, 8))}, 50)
    assert all(np.isfinite(v).all() and np.abs(v).max() <= 10 for k, v in s.items() if k != "in")


def test_local_plasticity_stability():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((500, 6)) * np.array([3, 1, 1, .5, .5, .2])
    W = rng.standard_normal((6, 1)) * 0.1
    for _ in range(2000):
        x = X[rng.integers(0, 500, 32)]
        W += oja(x, x @ W, W, eta=5e-3)
    assert abs(np.linalg.norm(W) - 1) < 0.1 and abs(W[0, 0]) > 0.95   # converges to top PC
    b = BCM(3); s = STDP(4, 3); el = EligibilityRule((4, 3))
    Wb = rng.standard_normal((4, 3)) * 0.1
    for _ in range(200):
        pre = rng.random((8, 4)); post = np.maximum(pre @ Wb, 0)
        for d in (b(pre, post), hebb(pre, post, W=Wb), el(pre, post, 0.5, Wb)):
            assert np.linalg.norm(d) <= 0.1 + 1e-9
        Wb += 0.1 * b(pre, post)
        s.step((rng.random(4) < 0.2).astype(float), (rng.random(3) < 0.2).astype(float))
    assert np.isfinite(Wb).all()
    Ws = homeostatic_scale(np.ones((4, 3)), np.full((8, 3), 0.01), target=0.1)
    assert (Ws > 1).all()


def test_recurrent_dust_agrees_with_bptt_and_halts_bounded():
    rng = np.random.default_rng(3)
    m = RecurrentRegion(1, 6, 1, rng)
    X = rng.standard_normal((32, 5, 1)); Y = rng.standard_normal((32, 1))
    gb = bptt_grads(m, X, Y)          # diagnostic only
    gd, _ = dust_grads(m, X, Y, np.random.default_rng(4), K=2048)
    for a, b in zip(gb, gd):
        cos = (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        assert cos > 0.8
    m2 = RecurrentRegion(1, 6, 1, rng, max_ponder=5, tol=1e-12)
    m2.forward(X)
    assert m2.last_depth <= 5 + 5


def test_dyna_imagination_runs_and_model_is_consistent():
    env = GridWorld(6, 0.15, 0.0, np.random.default_rng(5))
    ag = run_agent(env, DynaAgent(36, np.random.default_rng(6), 5), 500)
    assert ag.discrepancy(env) == 0.0 and ag.imagined_updates == 2500
    sr, _ = evaluate(env, ag)
    assert 0 <= sr <= 1
