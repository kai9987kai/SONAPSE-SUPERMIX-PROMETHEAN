"""Central-bank checkpoint reuse (PROMPT §3/§9 "disable central-bank checkpoint reuse" ablation).

Question: does a recurrent connectome trained inside SONAPSE (NEXUS store, *_connectome_latest.npz,
48x48) carry useful structure when reused as a fixed recurrent region in PROMETHEAN, compared with
controls that keep its statistics but destroy its learned structure?

Region: h_{t+1} = tanh(W_rec h_t + U x), T steps, h_0 = 0. U (64->48) is a fixed random projection
(same per seed across arms). Readout 48->10 trained STRICTLY forward-only (Dust reference) on digits.
Arms (all rescaled to the same spectral radius rho, so only structure differs):
  sonapse       W_rec from each SONAPSE checkpoint (every *_connectome_latest.npz found; 7 on 2026-12-02)
  shuffled      the same weights, randomly permuted entries (same weight distribution)
  random        Gaussian, rho-matched
  none          W_rec = 0 (feed-forward random features; reservoir effect removed)
Data: frozen splits from promethean.evaluation.data; test used only for the final number.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc
from promethean.core.nn import MLP, xent
from promethean.dust.reference import DustTrainer
from promethean.evidence.registry import summarise, paired, manifest
from adapters.sonapse import load_connectome_npz, DEFAULT_DIR

RHO, T, STEPS = 0.9, 5, 800


def radius(W):
    return float(np.max(np.abs(np.linalg.eigvals(W)))) or 1.0


def features(X, W, U):
    h = np.zeros((len(X), W.shape[0]))
    for _ in range(T):
        h = np.tanh(h @ W.T + X @ U)
    return h


def readout(F, y, Fte, yte, seed):
    m = MLP([F.shape[1], 10], np.random.default_rng(seed), scale=0.01)
    tr = DustTrainer(m, lambda o, c: xent(o, c, reduce=False), lr=0.1, rng=np.random.default_rng(seed + 1))
    r = np.random.default_rng(seed + 2)
    for _ in range(STEPS):
        j = r.integers(0, len(F), 64); tr.step(F[j], y[j])
    assert tr.backward_evals == 0
    return acc(m.forward(Fte), yte)


def run_seed(seed, D, banks):
    rng = np.random.default_rng(seed)
    n = banks[0].shape[0]
    U = rng.standard_normal((64, n)) * 0.3
    r = {}
    for bi, Wb in enumerate(banks):
        Ws = Wb * RHO / radius(Wb)
        Wsh = rng.permutation(Wb.ravel()).reshape(Wb.shape); Wsh = Wsh * RHO / radius(Wsh)
        Wr = rng.standard_normal(Wb.shape); Wr = Wr * RHO / radius(Wr)
        for name, W in (("sonapse", Ws), ("shuffled", Wsh), ("random", Wr), ("none", np.zeros_like(Wb))):
            F = features(D["Xtr"], W, U); Fte = features(D["Xte"], W, U)
            r[f"bank{bi}_{name}_test_acc"] = readout(F, D["ytr"], Fte, D["yte"], seed * 10 + bi)
    for name in ("sonapse", "shuffled", "random", "none"):
        r[f"mean_{name}_test_acc"] = float(np.mean([r[f"bank{b}_{name}_test_acc"] for b in range(len(banks))]))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    files = sorted(DEFAULT_DIR.rglob("*_connectome_latest.npz"))
    loaded = [load_connectome_npz(f) for f in files]
    banks = [b["W"] for b in loaded]
    print(f"{len(banks)} SONAPSE connectomes:", [f.name for f in files])
    D = data(); t0 = time.time()
    res = {s: run_seed(s, D, banks) for s in range(a.seeds)}
    S = summarise(res)
    for o in ("shuffled", "random", "none"):
        S[f"DIFF_sonapse_minus_{o}"] = paired(res, "mean_sonapse_test_acc", f"mean_{o}_test_acc")
    man = manifest("sonapse_reservoir", "central_bank_reuse_reservoir", S, vars(a), t0,
                   ["SONAPSE connectomes were trained on SONAPSE tasks, not digits",
                    "Spectral radius normalised to 0.9 in all arms; readout trained forward-only (Dust reference)",
                    "Small 48-unit regions; 7 source checkpoints"])
    man["source_checkpoints"] = [{"file": f.name, "sha256": b["sha256"], "step": b["step"]} for f, b in zip(files, loaded)]
    (ROOT / "evidence" / "sonapse_reservoir_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        if k.startswith(("mean", "DIFF")):
            print(f"{k:40s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
