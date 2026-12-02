"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/estimator_protocols.py); adapted for PROMETHEAN-full.
§10: estimator variance, FLOP accounting, and the four comparison protocols (Dust vs backprop).

Network 64-64-10 ReLU on digits (MVP frozen split).
(1) Estimator quality at matched forward budget F in {16, 64, 256} per layer: Dust port, node
    perturbation (antithetic), parameter-space ES (antithetic) — 20 independent estimates each, at
    init and after 200 Dust steps. Exact gradients are computed in this DIAGNOSTIC only.
    Reported: mean cosine to the exact gradient, relative variance tr(Var)/||g||^2.
(2) Protocols, Dust (lr 0.05) vs backprop SGD (lr 0.1 from MVP), test accuracy:
    matched-data     : both 600 steps x 64 examples (same sample stream)
    matched-compute  : equal analytic FLOPs (BP step = 3x forward FLOPs; Dust step FLOPs counted
                       from its actual reruns) -> BP gets the Dust FLOP budget, Dust its own
    matched-params   : identical architecture (both arms; stated, not a separate run)
    matched-wall-clock: each trained for the same CPU seconds (10 s) on this machine
FLOPs are a clearly labelled analytic proxy (2*m*n per matmul), not measured hardware counters.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc
from promethean.core.nn import MLP, xent
from promethean.core import backprop
from promethean.dust.reference import DustTrainer
from promethean.dust.nodepert import ForwardOnlyTrainer
from promethean.evidence.registry import summarise, paired, manifest

LF = lambda o, c: xent(o, c, reduce=False)
SIZES = [64, 64, 10]
FWD = 2 * (64 * 64 + 64 * 10)            # flops / example / full forward
HEAD = 2 * (64 * 10)


def flat(gs):
    return np.concatenate([np.concatenate([gW.ravel(), gb.ravel()]) for gW, gb in gs])


def es_grad(m, x, y, pairs, rng, sigma=0.02):
    params = [p for W, b in m.layers for p in (W, b)]
    g = [np.zeros_like(p) for p in params]
    for _ in range(pairs):
        eps = [rng.standard_normal(p.shape) for p in params]
        for p, e in zip(params, eps): p += sigma * e
        lp = LF(m.forward(x), y).mean()
        for p, e in zip(params, eps): p -= 2 * sigma * e
        lm = LF(m.forward(x), y).mean()
        for p, e in zip(params, eps): p += sigma * e
        for gi, e in zip(g, eps): gi += (lp - lm) / (2 * sigma * pairs) * e
    return np.concatenate([gi.ravel() for gi in g])


def estimator_quality(m, x, y, F, seed):
    exact = flat(backprop.grads(m, x, y))          # diagnostic only
    out = {}
    for name in ("dust", "nodepert", "es"):
        est = []
        for k in range(20):
            rng = np.random.default_rng(seed * 1000 + k)
            if name == "dust":
                g = DustTrainer(m, LF, K=F, nrep=min(F, 16), rng=rng).estimate(x, y)
                est.append(flat([g[i] for i in range(2)]))
            elif name == "nodepert":
                g = ForwardOnlyTrainer(m, LF, n_pert=F // 2, rng=rng).estimate(x, y)
                est.append(flat([g[i] for i in range(2)]))
            else:
                est.append(es_grad(m, x, y, F, rng))   # 2F forwards total = Dust/nodepert total over 2 layers
        E = np.array(est)
        cos = [(e @ exact) / (np.linalg.norm(e) * np.linalg.norm(exact) + 1e-12) for e in E]
        out[f"{name}_cos"] = float(np.mean(cos))
        out[f"{name}_relvar"] = float(E.var(0).sum() / (exact @ exact + 1e-12))
    return out


def dust_flops_per_step(B, K=16):
    # clean forward + K reruns from layer 0 (full) + K reruns from layer 1 (head only)
    return B * (FWD + K * FWD + K * HEAD)


def train_bp(X, y, steps, seed, lr=0.1, seconds=None):
    m = MLP(SIZES, np.random.default_rng(seed)); r = np.random.default_rng(seed + 1); t0 = time.time(); n = 0
    while (n < steps) if seconds is None else (time.time() - t0 < seconds):
        j = r.integers(0, len(X), 64)
        for i, (gW, gb) in enumerate(backprop.grads(m, X[j], y[j])):
            m.layers[i][0] -= lr * gW; m.layers[i][1] -= lr * gb
        n += 1
    return m, n


def train_dust(X, y, steps, seed, seconds=None):
    m = MLP(SIZES, np.random.default_rng(seed)); tr = DustTrainer(m, LF, lr=0.05, rng=np.random.default_rng(seed + 2))
    r = np.random.default_rng(seed + 1); t0 = time.time(); n = 0
    while (n < steps) if seconds is None else (time.time() - t0 < seconds):
        j = r.integers(0, len(X), 64); tr.step(X[j], y[j]); n += 1
    return m, n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); Xtr, ytr, Xte, yte = D["Xtr"], D["ytr"], D["Xte"], D["yte"]
    t0 = time.time(); res = {}
    for s in range(a.seeds):
        r = {}
        x, y = Xtr[:64], ytr[:64]
        m0 = MLP(SIZES, np.random.default_rng(s))
        mid, _ = train_dust(Xtr, ytr, 200, s)
        for tag, m in (("init", m0), ("mid", mid)):
            for F in (16, 64, 256):
                for k, v in estimator_quality(m, x, y, F, s).items():
                    r[f"var_{tag}_F{F}_{k}"] = v
        steps = 600
        md, _ = train_dust(Xtr, ytr, steps, s); mb, _ = train_bp(Xtr, ytr, steps, s)
        r["matched_data_dust"], r["matched_data_bp"] = acc(md.forward(Xte), yte), acc(mb.forward(Xte), yte)
        dust_flops = steps * dust_flops_per_step(64); bp_steps = int(dust_flops / (64 * 3 * FWD))
        r["dust_flops"], r["bp_steps_at_dust_flops"] = dust_flops, bp_steps
        mbc, _ = train_bp(Xtr, ytr, bp_steps, s)
        r["matched_compute_dust"], r["matched_compute_bp"] = r["matched_data_dust"], acc(mbc.forward(Xte), yte)
        # BP given only 1/33 of Dust's flops is the reverse view: Dust budget needed to match BP
        r["bp_flops_600_steps"] = steps * 64 * 3 * FWD
        mdw, nd = train_dust(Xtr, ytr, None, s, seconds=10); mbw, nb = train_bp(Xtr, ytr, None, s, seconds=10)
        r["matched_wallclock10s_dust"], r["matched_wallclock10s_bp"] = acc(mdw.forward(Xte), yte), acc(mbw.forward(Xte), yte)
        r["wallclock10s_dust_steps"], r["wallclock10s_bp_steps"] = nd, nb
        res[s] = r; print("seed", s, flush=True)
    S = summarise(res)
    for p in ("matched_data", "matched_compute", "matched_wallclock10s"):
        S[f"DIFF_{p}_dust_minus_bp"] = paired(res, f"{p}_dust", f"{p}_bp")
    man = manifest("estimator_protocols", "estimator_variance_and_protocols", S, vars(a), t0,
                   ["FLOPs analytic proxy", "Wall-clock on a shared CPU (NEXUS worker may be running)", "BP lr not tuned (0.1)"])
    (ROOT / "evidence" / "estimator_protocols_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:42s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
