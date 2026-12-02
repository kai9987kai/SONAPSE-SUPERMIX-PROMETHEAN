"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h2_nondiff.py); adapted for PROMETHEAN-full.
H2: forward-only learning through non-differentiable operations.

Network 64-64-10 on digits (labels), hidden activation in {relu, step (Heaviside), quant (ReLU
rounded to steps of 0.25, clipped at 2)}. step and quant have zero/undefined derivative a.e.
Optimisers, all ~33 forward evaluations of a 64-example batch per step, 600 steps:
  dust      : faithful Dust port (dust_ref.py), K=16 per layer                 [forward-only]
  nodepert  : MVP antithetic node perturbation + Adam, 8 pairs per layer       [forward-only]
  es        : parameter-space antithetic ES (all params), 16 pairs, SGD+momentum [forward-only]
  surrogate : BACKPROP baseline; relu exact, step uses sigmoid'(z/0.25) surrogate, quant uses a
              straight-through estimator (1 on [0,2]). 1 forward + 1 backward per step.
LR for each (optimiser, activation) is chosen on the VALIDATION split with selection seed 100;
reported test results use seeds 0..4 (disjoint from the selection seed).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc
from promethean.core.nn import MLP, xent, softmax
from promethean.dust.reference import DustTrainer
from promethean.dust.nodepert import ForwardOnlyTrainer
from promethean.evidence.registry import summarise, paired, manifest

ACTS = {
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "step": (lambda z: (z > 0).astype(float), lambda z: (lambda s: s * (1 - s) / 0.25)(1 / (1 + np.exp(-z / 0.25)))),
    "quant": (lambda z: np.clip(np.round(np.maximum(z, 0) * 4) / 4, 0, 2), lambda z: ((z > 0) & (z < 2)).astype(float)),
}
LF = lambda o, c: xent(o, c, reduce=False)
GRID = {"dust": (0.02, 0.05, 0.1), "nodepert": (0.003, 0.01, 0.03), "es": (0.001, 0.003, 0.01, 0.03), "surrogate": (0.03, 0.1, 0.3)}
STEPS, BS = 600, 64


def es_train(m, X, y, lr, rng, pairs=16, sigma=0.02, mom=0.9):
    params = [p for W, b in m.layers for p in (W, b)]
    buf = [np.zeros_like(p) for p in params]
    fe = 0
    for _ in range(STEPS):
        j = rng.integers(0, len(X), BS)
        g = [np.zeros_like(p) for p in params]
        for _ in range(pairs):
            eps = [rng.standard_normal(p.shape) for p in params]
            for p, e in zip(params, eps): p += sigma * e
            lp = LF(m.forward(X[j]), y[j]).mean()
            for p, e in zip(params, eps): p -= 2 * sigma * e
            lm = LF(m.forward(X[j]), y[j]).mean()
            for p, e in zip(params, eps): p += sigma * e
            fe += 2
            for gi, e in zip(g, eps): gi += (lp - lm) / (2 * sigma * pairs) * e
        for p, bf, gi in zip(params, buf, g):
            bf *= mom; bf += gi; p -= lr * bf
    return fe


def surrogate_train(m, X, y, lr, rng, dact):   # BACKPROP baseline (manual, surrogate derivative)
    for _ in range(STEPS):
        j = rng.integers(0, len(X), BS)
        out, acts, pre = m.forward(X[j], return_all=True)
        d = (softmax(out) - np.eye(10)[y[j]]) / BS
        for i in reversed(range(len(m.layers))):
            W = m.layers[i][0]
            gW, gb = acts[i].T @ d, d.sum(0)
            if i:
                d = (d @ W.T) * dact(pre[i - 1])
            m.layers[i][0] -= lr * gW; m.layers[i][1] -= lr * gb
    return STEPS


def train(opt, act, lr, seed, X, y):
    m = MLP([64, 64, 10], np.random.default_rng(500 + seed)); m.act = ACTS[act][0]
    rng = np.random.default_rng(seed + 900)
    t0 = time.time(); fe = 0
    if opt in ("dust", "nodepert"):
        tr = (DustTrainer(m, LF, lr=lr, K=16, nrep=16, rng=np.random.default_rng(seed + 901)) if opt == "dust"
              else ForwardOnlyTrainer(m, LF, lr=lr, n_pert=8, rng=np.random.default_rng(seed + 901)))
        for _ in range(STEPS):
            j = rng.integers(0, len(X), BS); tr.step(X[j], y[j])
        assert tr.backward_evals == 0; fe = tr.forward_evals
    elif opt == "es":
        fe = es_train(m, X, y, lr, rng)
    else:
        fe = surrogate_train(m, X, y, lr, rng, ACTS[act][1])
    return m, fe, time.time() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time()
    chosen = {}
    for act in ACTS:
        for opt, grid in GRID.items():
            vals = {}
            for lr in grid:
                m, _, _ = train(opt, act, lr, 100, D["Xtr"], D["ytr"])
                v = acc(m.forward(D["Xva"]), D["yva"]); vals[lr] = v if np.isfinite(v) else 0
            chosen[f"{opt}_{act}"] = max(vals, key=vals.get)
            print("select", opt, act, vals, flush=True)
    res = {}
    for s in range(a.seeds):
        r = {}
        for key, lr in chosen.items():
            opt, act = key.split("_")
            m, fe, wc = train(opt, act, lr, s, D["Xtr"], D["ytr"])
            r[f"{key}_test_acc"] = acc(m.forward(D["Xte"]), D["yte"])
            r[f"{key}_forward_evals"] = fe; r[f"{key}_seconds"] = wc
        res[s] = r; print("seed", s, flush=True)
    S = summarise(res)
    for act in ACTS:
        for o in ("es", "nodepert", "surrogate"):
            S[f"DIFF_{act}_dust_minus_{o}"] = paired(res, f"dust_{act}_test_acc", f"{o}_{act}_test_acc")
    man = manifest("h2_nondiff", "h2_nondiff", S, {**vars(a), "chosen_lr": chosen}, t0,
                   ["Toy 64-64-10 MLP on digits", "LR grids of 3-4 values per arm (ES grid extended after first run hit its lower edge) selected on validation (seed 100)",
                    "surrogate arm uses backprop; reported separately from forward-only arms"])
    (ROOT / "evidence" / "h2_nondiff_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        if "seconds" in k: continue
        print(f"{k:40s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
