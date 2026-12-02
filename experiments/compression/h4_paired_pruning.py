"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h4_paired_pruning.py); adapted for PROMETHEAN-full.
H4 paired test: do representation-aware criteria preserve TRANSFERABLE information better than
magnitude pruning, on the SAME network at the SAME exported size?

Per seed: donor A (64-64-10, all classes) and recipient B (64-48-10, classes 0-6), as in MVP E1.
A's hidden layer is pruned by each criterion at fractions 0.25 and 0.5 (structured: same unit count
-> same exported int8 bytes up to compression noise). All scoring uses train/validation/anchors only.
  magnitude | random | activation | representation (output distortion under ablation, MVP)
  | transfer (alignment degradation: drop in VALIDATION B->A transplant accuracy when unit is masked)
After pruning, the published Procrustes map B->A_pruned is REFIT on anchors (alignment re-evaluated).
DVs: A_pruned test acc; B->A_pruned transplant acc (all, unseen 7-9); int8 export bytes.
No recovery training (isolates the criterion).
"""
from __future__ import annotations
import argparse, json, sys, time, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc, KNOWN
from promethean.core.nn import MLP
from promethean.core import backprop
from promethean.alignment.procrustes import ProcrustesMap
from promethean.morphogenesis.structural import scores, remove_units
from promethean.compression.export import export_int8
from promethean.evidence.registry import summarise, paired, manifest

METHODS = ("magnitude", "random", "activation", "representation", "transfer")


def transfer_scores(A, B, Xan, Xva, yva):
    mp = ProcrustesMap.fit_published(B.hidden(Xan), A.hidden(Xan))
    H = mp(B.hidden(Xva))
    W, b = A.layers[1]
    base = acc(H @ W + b, yva)
    return np.array([base - acc((H * (np.arange(H.shape[1]) != i)) @ W + b, yva) +
                     1e-6 * np.abs(H[:, i]).mean() for i in range(H.shape[1])])   # tiny tie-break


def run_seed(seed, D):
    Xtr, ytr, Xva, yva, Xte, yte, Xan = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte", "Xan"))
    un = yte >= KNOWN
    A = backprop.train(MLP([64, 64, 10], np.random.default_rng(1000 + seed)), Xtr, ytr, epochs=40, rng=np.random.default_rng(seed))
    kb = ytr < KNOWN
    B = backprop.train(MLP([64, 48, 10], np.random.default_rng(2000 + seed)), Xtr[kb], ytr[kb], epochs=40, rng=np.random.default_rng(seed + 1))
    sc = {m: (transfer_scores(A, B, Xan, Xva, yva) if m == "transfer"
              else scores(A, Xva, 0, m, np.random.default_rng(seed + 15))) for m in METHODS}
    r = {}
    for frac in (0.25, 0.5):
        nk = int(round(64 * (1 - frac)))
        for m in METHODS:
            P = remove_units(A.copy(), 0, np.argsort(-sc[m])[:nk])
            mp = ProcrustesMap.fit_published(B.hidden(Xan), P.hidden(Xan))   # re-evaluate alignment
            head = lambda H: H @ P.layers[1][0] + P.layers[1][1]
            t = f"f{int(frac*100)}_{m}"
            r[f"{t}_A_test_acc"] = acc(P.forward(Xte), yte)
            r[f"{t}_transplant_all"] = acc(head(mp(B.hidden(Xte))), yte)
            r[f"{t}_transplant_unseen"] = acc(head(mp(B.hidden(Xte[un]))), yte[un])
            with tempfile.TemporaryDirectory() as d:
                r[f"{t}_int8_bytes"] = export_int8(P, Path(d) / "p.npz")["bytes"]
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time()
    res = {s: run_seed(s, D) for s in range(a.seeds)}
    S = summarise(res)
    for f in (25, 50):
        for m in ("representation", "transfer", "activation"):
            for dv in ("A_test_acc", "transplant_all", "transplant_unseen"):
                S[f"DIFF_f{f}_{m}_minus_magnitude_{dv}"] = paired(res, f"f{f}_{m}_{dv}", f"f{f}_magnitude_{dv}")
    man = manifest("h4_paired", "h4_paired_pruning", S, vars(a), t0,
                   ["Toy MLPs on digits", "Single pruned layer, no recovery", "transfer criterion uses validation labels (not test)"])
    (ROOT / "evidence" / "h4_paired_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:58s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
