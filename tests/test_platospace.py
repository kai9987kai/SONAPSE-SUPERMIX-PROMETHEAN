"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file tests/test_platospace.py); adapted for PROMETHEAN-full."""
import sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from promethean.alignment.procrustes import SharedSpace, ProcrustesMap, random_orthogonal, rsa, serialize_map, load_map


def _three(rng):
    Z = rng.standard_normal((300, 10)) * np.linspace(1, 4, 10)
    return [Z @ random_orthogonal(10, rng) * s + c for s, c in ((1, 0), (2, 3), (0.5, -1))]


def test_shared_space_recovers_mutual_rotations():
    Zs = _three(np.random.default_rng(0))
    S = SharedSpace(Zs, k=10)
    assert S.residual < 1e-8
    assert np.allclose(S.map(0, 2, Zs[0]), Zs[2], atol=1e-6)


def test_rsa_invariant_to_rotation_and_scale():
    Zs = _three(np.random.default_rng(1))
    assert rsa(Zs[0][:, :] - Zs[0].mean(0), (Zs[1] - Zs[1].mean(0))) > 0.999


def test_map_serialization_roundtrip_and_no_pickle():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((200, 8)); B = A @ random_orthogonal(8, rng)
    m = ProcrustesMap.fit(A, B, k=6, topology_signature="8x6")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.npz"; serialize_map(m, p); m2 = load_map(p)
    assert np.allclose(m(A), m2(A)) and m2.is_valid_for("8x6") and not m2.is_valid_for("8x7")
