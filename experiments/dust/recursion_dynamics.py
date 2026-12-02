"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/recursion_dynamics.py); adapted for PROMETHEAN-full.
RECURSIONCORE: dynamics-class study (mirrors the central bank's RECURSION finding: recurrent hosts
excel on smooth/oscillatory systems and saturate on discontinuous ones; linear control mandatory).

One-step prediction of a scalar series from a 12-step window, three dynamics classes:
  smooth   : sum of two sinusoids, random freq/phase per sequence
  spring   : damped driven oscillator (Euler), random damping/drive + small noise
  switch   : discontinuous square wave with random period/phase (register-like jumps)
Arms: hold (last value), AR(2) closed-form least squares (linear control), fixed-depth MLP
(window -> 32 -> 1, Dust), RNN-BPTT (backprop baseline), RNN-Dust (strict forward-only, sequence
Dust), RNN-BPTT with adaptive ponder (<=4 extra halting steps). 300 steps, batch 64; RNN-Dust K=8 draws per step-group.
Test RMSE on 1000 fresh sequences per class. Forward/backward counts recorded.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.recursion.region import RecurrentRegion, bptt_grads, dust_grads, mse
from promethean.core.nn import MLP
from promethean.dust.reference import DustTrainer
from promethean.evidence.registry import summarise, paired, manifest

T = 12


def gen(kind, n, rng):
    t = np.arange(T + 1)[None]
    if kind == "smooth":
        f = rng.uniform(0.1, 0.5, (n, 2)); p = rng.uniform(0, 2 * np.pi, (n, 2))
        s = 0.5 * np.sin(f[:, :1] * t + p[:, :1]) + 0.3 * np.sin(f[:, 1:] * t + p[:, 1:])
    elif kind == "spring":
        s = np.zeros((n, T + 1)); x = rng.uniform(-1, 1, n); v = rng.uniform(-1, 1, n)
        k = rng.uniform(0.2, 0.6, n); d = rng.uniform(0.02, 0.2, n); w = rng.uniform(0.1, 0.4, n); ph = rng.uniform(0, 6, n)
        for i in range(T + 1):
            s[:, i] = x
            a = -k * x - d * v + 0.3 * np.sin(w * i + ph)
            v = v + a; x = x + v
        s = np.clip(s, -3, 3) / 2 + 0.01 * rng.standard_normal(s.shape)
    else:
        per = rng.integers(3, 8, n)[:, None]; ph = rng.integers(0, 8, n)[:, None]
        s = np.where(((t + ph) // per) % 2 == 0, 0.8, -0.8) + 0.0 * t
    return s[:, :T, None], s[:, T:]


def ar2(Xtr, Ytr):
    A = np.c_[Xtr[:, -1, 0], Xtr[:, -2, 0], np.ones(len(Xtr))]
    w = np.linalg.lstsq(A, Ytr[:, 0], rcond=None)[0]
    return lambda X: (np.c_[X[:, -1, 0], X[:, -2, 0], np.ones(len(X))] @ w)[:, None]


def sgd(params, grads, buf, lr, mom=0.9):
    for p, g, b in zip(params, grads, buf):
        b *= mom; b += g; p -= lr * b


def run(kind, seed, steps=300):
    rng = np.random.default_rng(seed)
    Xtr, Ytr = gen(kind, 4000, rng); Xte, Yte = gen(kind, 1000, np.random.default_rng(10_000 + seed))
    rmse = lambda P: float(np.sqrt(((P - Yte) ** 2).mean()))
    r = {"hold": rmse(Xte[:, -1]), "ar2": rmse(ar2(Xtr, Ytr)(Xte))}
    # fixed-depth MLP (Dust)
    mlp = MLP([T, 32, 1], np.random.default_rng(seed + 1))
    tr = DustTrainer(mlp, lambda o, c: mse(o, c), lr=0.05, rng=np.random.default_rng(seed + 2))
    for _ in range(steps):
        j = rng.integers(0, 4000, 64); tr.step(Xtr[j, :, 0], Ytr[j])
    r["mlp_dust"] = rmse(mlp.forward(Xte[:, :, 0]))
    for name, mode, ponder in (("rnn_bptt", "bptt", 0), ("rnn_dust", "dust", 0), ("rnn_bptt_ponder", "bptt", 4)):
        m = RecurrentRegion(1, 24, 1, np.random.default_rng(seed + 3), max_ponder=ponder)
        buf = [np.zeros_like(p) for p in m.params()]; fe = 0; t0 = time.time()
        for _ in range(steps):
            j = rng.integers(0, 4000, 64)
            if mode == "bptt":
                g = bptt_grads(m, Xtr[j], Ytr[j]); fe += 1; lr = 0.05
            else:
                g, f = dust_grads(m, Xtr[j], Ytr[j], rng, K=8); fe += f; lr = 0.05
            sgd(m.params(), g, buf, lr)
        r[name] = rmse(m.forward(Xte)); r[f"{name}_forward_evals"] = fe; r[f"{name}_seconds"] = time.time() - t0
        if ponder:
            r[f"{name}_mean_depth"] = m.last_depth
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    t0 = time.time(); res = {}
    for s in range(a.seeds):
        r = {}
        for kind in ("smooth", "spring", "switch"):
            for k, v in run(kind, s).items():
                r[f"{kind}_{k}"] = v
        res[s] = r; print("seed", s, flush=True)
    S = summarise(res)
    for kind in ("smooth", "spring", "switch"):
        for o in ("ar2", "mlp_dust", "rnn_bptt"):
            S[f"DIFF_{kind}_{o}_minus_rnn_dust_rmse"] = paired(res, f"{kind}_{o}", f"{kind}_rnn_dust")
        S[f"DIFF_{kind}_ar2_minus_rnn_bptt_rmse"] = paired(res, f"{kind}_ar2", f"{kind}_rnn_bptt")
    man = manifest("recursion_dynamics", "recursion_dynamics_class", S, vars(a), t0,
                   ["Synthetic scalar series", "LR 0.05 fixed for all RNN arms (not tuned)", "Sequence Dust is an experimental extension"])
    (ROOT / "evidence" / "recursion_dynamics_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        if "seconds" in k: continue
        print(f"{k:45s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
