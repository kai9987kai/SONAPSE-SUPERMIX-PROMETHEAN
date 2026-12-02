"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file tests/test_integrity.py); adapted for PROMETHEAN-full."""
import sys, json, hashlib, subprocess
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.core.nn import MLP, soft_xent, softmax
from promethean.dust.reference import DustTrainer
from promethean.distillation.composite import CompositeLoss, consensus, teacher_agreement
from promethean.imagination.gridworld import GridWorld, DynaAgent, run_agent


def _h(m):
    return hashlib.sha256(b"".join(W.tobytes() + b.tobytes() for W, b in m.layers)).hexdigest()


def test_frozen_teacher_integrity_during_student_training():
    rng = np.random.default_rng(0); T = MLP([8, 16, 4], rng); h0 = _h(T)
    X = rng.random((200, 8)); P = softmax(T.forward(X))
    s = MLP([8, 6, 4], rng); tr = DustTrainer(s, lambda o, c: soft_xent(o, c, reduce=False), rng=rng)
    for _ in range(30):
        j = rng.integers(0, 200, 32); tr.step(X[j], P[j])
    assert _h(T) == h0


def test_distillation_objective_minimised_by_teacher_and_disagreement_weighting():
    rng = np.random.default_rng(1); Pt = softmax(rng.standard_normal((20, 5)) * 2)
    L = CompositeLoss(0, 1, normalise=False, T=1.0)
    l_teacher = L(np.log(Pt), {"teacher_p": Pt}).mean()
    l_other = L(rng.standard_normal((20, 5)), {"teacher_p": Pt}).mean()
    assert l_teacher < l_other
    same = np.stack([Pt, Pt, Pt]); diff = np.stack([np.eye(5)[[0] * 20], np.eye(5)[[1] * 20], np.eye(5)[[2] * 20]])
    assert np.allclose(teacher_agreement(same), 1) and (teacher_agreement(diff) < 0.5).all()
    M, w = consensus(diff, y=np.full(20, 4))
    assert (w == 0).all()   # consensus disagrees with label -> no distillation weight


def test_replay_determinism():
    a = [run_agent(GridWorld(6, .15, .2, np.random.default_rng(3)), DynaAgent(36, np.random.default_rng(4), 5), 300).Q for _ in range(2)]
    assert np.array_equal(a[0], a[1])


def test_evidence_manifest_schema_and_registered_ids():
    pytest.importorskip("nexus_research")
    from nexus_research.schemas import ExperimentManifest
    for f in (ROOT / "evidence").glob("*_results.json"):
        m = json.loads(f.read_text())["manifest"]
        m.setdefault("computational_budget", {})["wall_clock_seconds"] = m.pop("wall_clock_seconds", None)
        ExperimentManifest(**m)


def test_pipeline_config_validates_and_lists():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "pipeline.py"), "--list"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0 and "stage  0" in out.stdout


def test_central_bank_adapter_loads_safely_if_present():
    from adapters.supermix.tether_donors import load_bank, available_seeds, DEFAULT_DIR
    if not DEFAULT_DIR.exists():
        pytest.skip("central bank checkpoints not on this machine")
    E, sp, meta = load_bank(available_seeds()[0])
    assert len(E) == 3 and len(meta["sha256"]) == 64
    assert not (set(sp["train"]) & set(sp["test"]))
