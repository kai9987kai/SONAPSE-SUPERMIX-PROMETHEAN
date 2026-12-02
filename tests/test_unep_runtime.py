"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file tests/test_unep_runtime.py); adapted for PROMETHEAN-full."""
import sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from promethean.serialization.unep import Packet, Contract, BridgeRegistry, check
from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal
from promethean.runtime.utils import atomic_write_json, ExperimentConfig, assert_no_leakage, assert_disjoint_rows
from promethean.core.nn import MLP
from promethean.compression.export import export_compact, load_compact, infer, export_int8


def test_unep_roundtrip_check_and_chained_conversion():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((300, 6)); R1 = random_orthogonal(6, rng); R2 = random_orthogonal(6, rng)
    B = A @ R1; C = B @ R2
    reg = BridgeRegistry()
    reg.register(("a", "h"), ("b", "h"), ProcrustesMap.fit_published(A, B), "ab")
    reg.register(("b", "h"), ("c", "h"), ProcrustesMap.fit_published(B, C), "bc")
    p = Packet(A, "a", "h", "vision")
    with tempfile.TemporaryDirectory() as d:
        p.save(Path(d) / "p.npz"); p2 = Packet.load(Path(d) / "p.npz")
    out = reg.convert(p2, Contract("c", "h", 6))
    assert np.allclose(out.states, C, atol=1e-8) and out.alignment_id == "ab+bc"
    assert check(Packet(A[:, :4], "a", "h", "vision"), Contract("c", "h", 6))
    try:
        reg.convert(p, Contract("z", "h", 6)); raise AssertionError
    except LookupError:
        pass


def test_runtime_atomic_config_and_leakage():
    with tempfile.TemporaryDirectory() as d:
        atomic_write_json(Path(d) / "x.json", {"a": 1}); assert (Path(d) / "x.json").read_text().strip().startswith("{")
    try:
        ExperimentConfig("bad name!", "x.py"); raise AssertionError
    except ValueError:
        pass
    assert assert_no_leakage([1, 2], [3, 4])
    try:
        assert_no_leakage([1, 2], [2, 3]); raise AssertionError
    except AssertionError as e:
        assert "leakage" in str(e)
    X = np.random.default_rng(0).random((10, 4))
    try:
        assert_disjoint_rows(X[:6], X[5:]); raise AssertionError
    except AssertionError as e:
        assert "identical rows" in str(e)


def test_quantisation_error_size_and_standalone_inference():
    rng = np.random.default_rng(1); m = MLP([64, 32, 10], rng); X = rng.random((50, 64))
    ref = m.forward(X)
    sizes = {}
    with tempfile.TemporaryDirectory() as d:
        for bits, rank in ((8, None), (4, None), (8, 8)):
            info = export_compact(m, Path(d) / f"{bits}{rank}.npz", bits=bits, rank=rank)
            out = infer(load_compact(Path(d) / f"{bits}{rank}.npz"), X)
            rel = np.linalg.norm(out - ref) / np.linalg.norm(ref)
            assert rel < {8: 0.02, 4: 0.3}[bits] or rank, (bits, rank, rel)
            sizes[(bits, rank)] = info["weight_bytes_raw"]
    assert sizes[(4, None)] < sizes[(8, None)] and sizes[(8, 8)] < sizes[(8, None)]
