"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h3_h10_structural.py); adapted for PROMETHEAN-full.
H3 (alignment-guided neurogenesis) and H10 (self-repair) — strictly forward-only (Dust port).

Donor A: 64-64-10 backprop-pretrained on all classes (central-bank-style specialist).
H3: student 64-16-10 trained 300 Dust steps, then +16 hidden units, then 300 more steps.
  init of new units' incoming weights: random | net2net (copy+jitter of existing units, outgoing
  halved for copies & originals -> function preserving) | donor_aligned (copy the 16 donor units
  whose anchor activations are LEAST linearly explained by the student's current hidden layer:
  ridge R^2 on the unlabelled anchor split) | donor_random_units (16 random donor units; control
  for "donor weights at all" vs alignment-based choice). Outgoing weights of new units ~0.01.
  Controls: no growth (300 more steps at 16 units), wide-from-start (32 units, 600 steps).
H10: a trained 64-32-10 student (600 Dust steps) is lesioned (50% hidden units removed). Recovery,
  200 steps each: none | dust_finetune | dust_regrow_random (+16 random units) |
  dust_regrow_donor (+16 donor_aligned units) | eligibility_only (three-factor local rule on layer 0,
  no Dust).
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
from promethean.morphogenesis.structural import grow, remove_units
from promethean.plasticity.rules import EligibilityRule
from promethean.evidence.registry import summarise, paired, manifest

LF = lambda o, c: xent(o, c, reduce=False)


def dust(m, X, y, steps, seed):
    tr = DustTrainer(m, LF, lr=0.05, rng=np.random.default_rng(seed))
    r = np.random.default_rng(seed + 1)
    for _ in range(steps):
        j = r.integers(0, len(X), 64); tr.step(X[j], y[j])
    assert tr.backward_evals == 0
    return m


def donor_units(A, student, Xan, n, mode, rng):
    HA = A.hidden(Xan); HS = student.hidden(Xan)
    if mode == "donor_random_units":
        sel = rng.choice(HA.shape[1], n, replace=False)
    else:
        Z = np.c_[HS, np.ones(len(HS))]
        W = np.linalg.solve(Z.T @ Z + 1e-2 * np.eye(Z.shape[1]), Z.T @ HA)
        res = ((HA - Z @ W) ** 2).sum(0) / (((HA - HA.mean(0)) ** 2).sum(0) + 1e-9)
        sel = np.argsort(-res)[:n]
    return A.layers[0][0][:, sel].copy(), A.layers[0][1][sel].copy()


def add_units(m, mode, n, rng, A=None, Xan=None):
    m = m.copy()
    if mode == "net2net":
        W, b = m.layers[0]; Wn = m.layers[1][0]
        src = rng.choice(W.shape[1], n, replace=W.shape[1] < n)
        m.layers[0][0] = np.hstack([W, W[:, src] + 0.01 * rng.standard_normal((W.shape[0], n))])
        m.layers[0][1] = np.concatenate([b, b[src]])
        Wn = Wn.copy()
        out_new = Wn[src] / 2
        for s in src:
            Wn[s] /= 2
        m.layers[1][0] = np.vstack([Wn, out_new])
        return m
    if mode in ("donor_aligned", "donor_random_units"):
        Wd, bd = donor_units(A, m, Xan, n, mode, rng)  # residual w.r.t. the student's existing units
    m = grow(m, 0, n, rng)
    if mode in ("donor_aligned", "donor_random_units"):
        m.layers[0][0][:, -n:] = Wd; m.layers[0][1][-n:] = bd
    return m


def run_seed(seed, D):
    Xtr, ytr, Xva, yva, Xte, yte, Xan = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte", "Xan"))
    rng = np.random.default_rng(seed)
    A = backprop.train(MLP([64, 64, 10], np.random.default_rng(1000 + seed)), Xtr, ytr, epochs=40, rng=np.random.default_rng(seed))
    r = {}
    # ---- H3 ----
    base = dust(MLP([64, 16, 10], np.random.default_rng(seed + 20)), Xtr, ytr, 300, seed + 21)
    r["H3_before_growth"] = acc(base.forward(Xte), yte)
    for mode in ("random", "net2net", "donor_aligned", "donor_random_units"):
        m = add_units(base, mode, 16, np.random.default_rng(seed + 22), A, Xan)
        r[f"H3_{mode}_at_birth"] = acc(m.forward(Xte), yte)
        r[f"H3_{mode}"] = acc(dust(m, Xtr, ytr, 300, seed + 23).forward(Xte), yte)
    r["H3_no_growth"] = acc(dust(base.copy(), Xtr, ytr, 300, seed + 23).forward(Xte), yte)
    r["H3_wide_from_start"] = acc(dust(MLP([64, 32, 10], np.random.default_rng(seed + 20)), Xtr, ytr, 600, seed + 21).forward(Xte), yte)
    # ---- H10 ----
    st = dust(MLP([64, 32, 10], np.random.default_rng(seed + 30)), Xtr, ytr, 600, seed + 31)
    r["H10_intact"] = acc(st.forward(Xte), yte)
    keep = np.sort(rng.choice(32, 16, replace=False))
    dam = remove_units(st.copy(), 0, keep)
    r["H10_damaged"] = acc(dam.forward(Xte), yte)
    r["H10_dust_finetune"] = acc(dust(dam.copy(), Xtr, ytr, 200, seed + 32).forward(Xte), yte)
    r["H10_dust_regrow_random"] = acc(dust(add_units(dam, "random", 16, np.random.default_rng(seed + 33)), Xtr, ytr, 200, seed + 32).forward(Xte), yte)
    r["H10_dust_regrow_donor"] = acc(dust(add_units(dam, "donor_aligned", 16, np.random.default_rng(seed + 33), A, Xan), Xtr, ytr, 200, seed + 32).forward(Xte), yte)
    m = dam.copy(); el = EligibilityRule(m.layers[0][0].shape, eta=1e-2); bl = None; rr = np.random.default_rng(seed + 34)
    for _ in range(200):
        j = rr.integers(0, len(Xtr), 64); _, acts, _ = m.forward(Xtr[j], return_all=True)
        l = LF(acts[-1], ytr[j]).mean(); bl = l if bl is None else 0.9 * bl + 0.1 * l
        m.layers[0][0] += el(acts[0], acts[1], bl - l, m.layers[0][0])
    r["H10_eligibility_only"] = acc(m.forward(Xte), yte)
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time()
    res = {s: run_seed(s, D) for s in range(a.seeds)}
    S = summarise(res)
    for o in ("random", "net2net", "donor_random_units", "no_growth"):
        S[f"DIFF_H3_donor_aligned_minus_{o}"] = paired(res, "H3_donor_aligned", f"H3_{o}")
    for o in ("dust_finetune", "dust_regrow_random", "eligibility_only"):
        S[f"DIFF_H10_dust_regrow_donor_minus_{o}"] = paired(res, "H10_dust_regrow_donor", f"H10_{o}")
    S["DIFF_H10_dust_finetune_minus_damaged"] = paired(res, "H10_dust_finetune", "H10_damaged")
    man = manifest("h3_h10_structural", "h3_h10_structural", S, vars(a), t0,
                   ["Toy digits MLPs; all student updates forward-only (Dust port)", "Donor backprop-pretrained"])
    (ROOT / "evidence" / "h3_h10_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:45s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
