"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/graft_bridges.py); adapted for PROMETHEAN-full.
PLATOGRAFT vs conventional bridges in the one setting where alignment mattered (H1 zero-shot):
recipient B sees the left image half (frozen encoder AND frozen head); donor A sees the right half.
Bridge maps h_A -> B's hidden space; B's frozen head reads (1-g) h_B + g * bridge(h_A), g on VAL.

Bridges (all fitted on the unlabelled anchor split unless noted):
  procrustes_published | procrustes_pulse (PLATOGRAFT bounded diffusion, 3 steps) |
  lstsq (dense linear adapter, closed form) | mlp_adapter (64-64-48 regression, Dust, anchors) |
  attention (softmax(q k^T / tau) retrieval over anchor pairs: keys = h_A anchors, values = h_B
  anchors; tau on VAL) | stitch (linear stitching layer trained end-to-end through B's frozen head
  with the task loss on LABELLED train images, Dust — uses labels, others do not) |
  random_orthogonal (control).
DV: test accuracy; parameters of each bridge; fit cost (forward evals).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc
from promethean.core.nn import MLP, xent, softmax
from promethean.core import backprop
from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal
from promethean.platograft.graft import PlatoGraft, knn_adjacency
from promethean.dust.reference import DustTrainer
from promethean.evaluation.data import LEFT as L, RIGHT as Rt
from promethean.alignment.procrustes import LstsqMap
from promethean.evidence.registry import summarise, paired, manifest


def run_seed(seed, D):
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xva, yva, Xte, yte, Xan = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte", "Xan"))
    B = backprop.train(MLP([32, 48, 10], np.random.default_rng(2000 + seed)), Xtr[:, L], ytr, epochs=40, rng=np.random.default_rng(seed + 1))
    A = backprop.train(MLP([32, 64, 10], np.random.default_rng(1000 + seed)), Xtr[:, Rt], ytr, epochs=40, rng=np.random.default_rng(seed))
    hA = lambda X: A.hidden(X[:, Rt]); hB = lambda X: B.hidden(X[:, L])
    headB = lambda H: H @ B.layers[1][0] + B.layers[1][1]
    HA, HB = hA(Xan), hB(Xan)
    pub = ProcrustesMap.fit_published(HA, HB)
    adj = knn_adjacency(B.layers[0][0], k=4)
    rnd = ProcrustesMap.fit_published(HA, HB); rnd.R = random_orthogonal(64, rng)[:, :48]
    # dense nonlinear adapter by forward-only regression on anchors
    mlp = MLP([64, 64, 48], np.random.default_rng(seed + 3))
    tr = DustTrainer(mlp, lambda o, c: ((o - c) ** 2).mean(1), lr=0.02, rng=np.random.default_rng(seed + 4))
    r_ = np.random.default_rng(seed + 5)
    for _ in range(800):
        j = r_.integers(0, len(HA), 64); tr.step(HA[j], HB[j])
    mlp_fe = tr.forward_evals
    # stitching layer: linear 64->48 trained through frozen B head with task loss (labels)
    st = MLP([64, 48], np.random.default_rng(seed + 6), scale=0.01)
    st.layers[0][0] = pub.s * pub.R.copy() * 0  # start from zero map (fair: no Procrustes init)
    Htr_A, Htr_B = hA(Xtr), hB(Xtr)
    def stitch_loss(o, idx):
        mix = 0.5 * Htr_B[idx] + 0.5 * o
        return xent(headB(mix), ytr[idx], reduce=False)
    tr2 = DustTrainer(st, stitch_loss, lr=0.05, sigma_head=0.2, rng=np.random.default_rng(seed + 7))
    for _ in range(800):
        j = r_.integers(0, len(Xtr), 64); tr2.step(Htr_A[j], j)
    def attention(tau):
        def f(H):
            Q = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-9); Kk = HA / (np.linalg.norm(HA, axis=1, keepdims=True) + 1e-9)
            return softmax(Q @ Kk.T / tau) @ HB
        return f
    taus = {t: attention(t) for t in (0.02, 0.05, 0.1)}
    tv = {t: max(acc(headB((1 - g) * hB(Xva) + g * f(hA(Xva))), yva) for g in (0.25, 0.5, 0.75)) for t, f in taus.items()}
    bridges = {
        "procrustes_published": (pub, 64 * 48 + 1 + 64 + 48),
        "procrustes_pulse": (lambda H: PlatoGraft(pub, pulse_steps=3, adjacency=adj)(H), 64 * 48 + 1 + 64 + 48),
        "lstsq": (LstsqMap(HA, HB), 64 * 48 + 64 + 48),
        "mlp_adapter": (mlp.forward, mlp.n_params()),
        "attention": (taus[max(tv, key=tv.get)], HA.size + HB.size),
        "stitch_supervised": (st.forward, st.n_params()),
        "random_orthogonal": (rnd, 64 * 48),
    }
    r = {"B_alone": acc(B.forward(Xte[:, L]), yte), "mlp_adapter_fit_forward_evals": mlp_fe}
    for n, (f, npar) in bridges.items():
        vals = {g: acc(headB((1 - g) * hB(Xva) + g * f(hA(Xva))), yva) for g in (0.0, 0.25, 0.5, 0.75, 1.0)}
        g = max(vals, key=vals.get)
        r[f"{n}_test"] = acc(headB((1 - g) * hB(Xte) + g * f(hA(Xte))), yte)
        r[f"{n}_gate"] = g; r[f"{n}_params"] = npar
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time()
    res = {s: run_seed(s, D) for s in range(a.seeds)}
    S = summarise(res)
    for o in ("lstsq", "mlp_adapter", "attention", "stitch_supervised", "procrustes_pulse", "random_orthogonal"):
        S[f"DIFF_procrustes_minus_{o}"] = paired(res, "procrustes_published_test", f"{o}_test")
    man = manifest("graft_bridges", "platograft_bridge_comparison", S, vars(a), t0,
                   ["Split-view digits proxy", "stitch uses labels; other bridges are label-free"])
    (ROOT / "evidence" / "graft_bridges_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:42s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
