"""Tests for live training, the previously-empty subpackages and the SONAPSE adapter."""
import sys, time
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.core.nn import MLP
from promethean.neurons import LIFLayer, DualSomaLayer, step_act, sign_act
from promethean.memory import ReplayBuffer
from promethean.routing import TopKRouter
from promethean.pruning import platoprune, importance
from promethean.multimodal import expressions, encode, decode
from promethean.multimodal.symbolic import value
from promethean.runtime import live as livemod

rng = np.random.default_rng(0)


def test_lif_bounded_and_nondifferentiable():
    L = LIFLayer(8, 5, rng, T=10)
    x = rng.standard_normal((20, 8)) * 3
    r, tr = L.forward(x, return_trace=True)
    assert r.min() >= 0 and r.max() <= 1 and set(np.unique(tr)) <= {0.0, 1.0}
    assert not L.contract().differentiable
    assert set(np.unique(step_act(np.array([-1., 2.])))) == {0., 1.} and sign_act(np.array([-3.]))[0] == -1


def test_dual_soma_gate_bounded():
    D = DualSomaLayer(6, 3, 4, rng)
    x, c = rng.standard_normal((10, 6)), rng.standard_normal((10, 3)) * 100
    out, basal, _ = D.forward(x, c, return_compartments=True)
    assert np.all(out >= 0) and np.all(out <= 2 * basal + 1e-9)
    assert np.allclose(D.forward(x), basal)


def test_replay_capacity_determinism_roundtrip():
    def fill(seed):
        rb = ReplayBuffer(50, 4, seed=seed)
        rb.add(np.arange(800).reshape(200, 4) * 1.0, np.arange(200) % 10); return rb
    a, b = fill(1), fill(1)
    assert len(a) == 50 and a.seen == 200 and np.array_equal(a.X, b.X)
    idx, X, y = a.sample(16, prioritized=True); a.update_loss(idx, np.ones(16) * 5)
    c = ReplayBuffer.from_bytes(a.to_bytes())
    assert np.array_equal(c.X[:c.n], a.X[:a.n]) and c.seen == 200


def test_replay_per_class_quota():
    rb = ReplayBuffer(100, 2, seed=0, per_class=5)
    rb.add(rng.standard_normal((300, 2)), rng.integers(0, 3, 300))
    assert max(np.bincount(rb.y[:rb.n])) <= 5


def test_router_topk_and_closed_form_gate():
    class Const:
        def __init__(s, v): s.v = v
        def forward(s, x): return np.full((len(x), 2), s.v)
    X = np.vstack([rng.normal(-3, .3, (50, 2)), rng.normal(3, .3, (50, 2))])
    R = TopKRouter(2, [Const(0.), Const(1.)], k=1)
    R.fit_gate_closed_form(X, np.r_[np.zeros(50, int), np.ones(50, int)])
    out = R.forward(X)
    assert (out[:50] == 0).all() and (out[50:] == 1).all() and R.balance() > 0.99


def test_platoprune_gate_rejects_large_drop():
    from promethean.evaluation.data import data
    from promethean.core import backprop
    D = data()
    m = backprop.train(MLP([64, 24, 10], np.random.default_rng(1)), D["Xtr"], D["ytr"], epochs=15)
    s, terms = importance(m, D["Xva"], D["yva"])
    assert len(s) == 24 and set(terms) >= {"loss", "rep", "act", "red", "cost"}
    kept, dec = platoprune(m, D["Xva"], D["yva"], 0.25, max_drop=0.05)
    assert dec.accepted and kept.sizes == [64, 18, 10]
    same, dec2 = platoprune(m, D["Xva"], D["yva"], 0.95, max_drop=0.0)
    assert not dec2.accepted and same is m


def test_symbolic_modality_values():
    r = np.random.default_rng(3)
    for v in range(10):
        for s in expressions(v, r, 20):
            assert value(s) == v
    s = expressions(7, r, 5)
    assert decode(encode(s)) == s


def test_live_trainer_continue_forward_only_and_save(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    src = sorted((ROOT / "checkpoints").glob("promethean_seed_nano_dust_s*.npz"))[0]
    (tmp_path / "checkpoints" / src.name).write_bytes(src.read_bytes())
    L = livemod.LiveTrainer(tmp_path)
    assert L.parent.endswith(src.name)
    a0 = L.status()["val_acc"]
    L.configure("dust", 0.05, 64)
    for _ in range(5):
        L._one_step()
    s = L.status()
    assert s["step"] == 5 and s["backward_evals"] == 0 and s["strict_forward_only"]
    assert len(s["examples"]) == 24 and abs(a0 - s["val_acc"]) < 0.2
    meta = L.save()
    assert meta["strict_forward_only_this_session"] and meta["backward_evals"] == 0
    # the saved model is now the latest finished model and reloads exactly
    W = [w.copy() for w, _ in L.model.layers]
    L2 = livemod.LiveTrainer(tmp_path)
    assert L2.parent.endswith(meta["name"] + ".npz")
    assert all(np.allclose(a, b, atol=1e-6) for a, (b, _) in zip(W, L2.model.layers))


def test_live_trainer_thread_start_pause_and_hybrid_flag(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    L = livemod.LiveTrainer(tmp_path)               # no checkpoint -> fresh init
    L.configure("backprop", 0.1)
    L.start(); time.sleep(0.5); L.pause()
    s = L.status()
    assert not s["running"] and s["step"] > 0 and s["backward_evals"] > 0 and not s["strict_forward_only"]
    L.grow(4); assert L.status()["arch"][1] == 36
    L.prune(0.25, "magnitude"); assert L.status()["arch"][1] == 27


@pytest.mark.skipif(not Path(r"C:\Users\kai99\Desktop\kjk\data\checkpoints\sonapse").exists(), reason="NEXUS store not present")
def test_sonapse_adapter_reads_store_safely():
    from adapters.sonapse import discover, load_connectome_npz, load_csr_npz
    inv = discover()
    kinds = {r["kind"] for r in inv if r["loadable"]}
    assert {"dense_connectome", "csr_sparse", "scx_hdf5"} <= kinds
    bad = [r for r in inv if not r["loadable"]]
    assert all("Object arrays" in r["error"] or "pickle" in r["error"].lower() for r in bad)
    c = next(r for r in inv if r["kind"] == "dense_connectome")
    W = load_connectome_npz(c["path"])["W"]; assert W.shape[0] == W.shape[1]
    s = next(r for r in inv if r["kind"] == "csr_sparse")
    m = load_csr_npz(s["path"]); assert np.count_nonzero(m["W"]) <= m["nnz"]
