"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h6_crossmodal.py); adapted for PROMETHEAN-full.
H6 / §6: cross-modal representation circulation between a VISUAL region and a SYMBOLIC-TEXT region.

Visual region V: MLP 64-48-10 on 8x8 digit images, trained (backprop pretraining) on classes 0-6 ONLY.
Text region T: MLP over character one-hots of short symbolic strings whose value is a digit, e.g.
  "3+4", "9-2", "2*3", "8/4", "seven", "VII", trained on values 0-9 (backprop pretraining).
Paired anchors: (image, string with the same value) for values 0-6 ONLY (no 7-9 pair is ever seen).
PLATOSPACE fits V->T (published Procrustes) on the anchor pairs.
Held-out cross-modal transfer: images of 7, 8, 9 -> V hidden -> map -> T's frozen head.
Controls: random orthogonal map, shuffled anchor pairing, a map fitted on 0-6 pairs but evaluated
for 0-6 (in-distribution reference). Then H5-style consolidation: V's own head learns from the
transplanted text-head outputs on UNLABELLED images (strict forward-only Dust), T is deleted, and V
alone is evaluated on 7-9 (text-free inference). Control: self-distillation.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc, KNOWN
from promethean.core.nn import MLP, softmax, soft_xent
from promethean.core import backprop
from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal
from promethean.dust.reference import DustTrainer
from promethean.evidence.registry import summarise, paired, manifest

from promethean.multimodal.symbolic import VOCAB, WORDS, ROMAN, LEN, expressions, encode  # moved to package


def run_seed(seed, D):
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte, Xan, Xva = (D[k] for k in ("Xtr", "ytr", "Xte", "yte", "Xan", "Xva"))
    # text region on all values
    ty = rng.integers(0, 10, 4000); tx = encode([expressions(v, rng, 1)[0] for v in ty])
    T = backprop.train(MLP([tx.shape[1], 64, 10], np.random.default_rng(seed + 100)), tx, ty, epochs=40, rng=np.random.default_rng(seed))
    tey = rng.integers(0, 10, 1000); tex = encode([expressions(v, rng, 1)[0] for v in tey])
    r = {"text_test_acc": acc(T.forward(tex), tey)}
    kb = ytr < KNOWN
    V = backprop.train(MLP([64, 48, 10], np.random.default_rng(seed + 200)), Xtr[kb], ytr[kb], epochs=40, rng=np.random.default_rng(seed + 1))
    un = yte >= KNOWN
    r["vision_alone_all"] = acc(V.forward(Xte), yte); r["vision_alone_unseen"] = acc(V.forward(Xte[un]), yte[un])
    # paired anchors: training images of classes 0-6 with an independent string of the same value
    ai = np.where(ytr < KNOWN)[0]; ai = rng.choice(ai, 400, replace=False)
    astr = encode([expressions(int(v), rng, 1)[0] for v in ytr[ai]])
    HV, HT = V.hidden(Xtr[ai]), T.hidden(astr)
    headT = lambda H: H @ T.layers[1][0] + T.layers[1][1]
    pub = ProcrustesMap.fit_published(HV, HT)
    rnd = ProcrustesMap.fit_published(HV, HT); rnd.R = random_orthogonal(64, rng)[:48]
    shf = ProcrustesMap.fit_published(HV, HT[rng.permutation(len(HT))])
    lsq_W = np.linalg.lstsq(np.c_[HV - HV.mean(0), np.ones(len(HV))], HT, rcond=None)[0]
    lsq = lambda H: np.c_[H - HV.mean(0), np.ones(len(H))] @ lsq_W
    for n, f in (("procrustes", pub), ("random_orthogonal", rnd), ("shuffled_pairs", shf), ("lstsq", lsq)):
        r[f"xmodal_{n}_unseen"] = acc(headT(f(V.hidden(Xte[un]))), yte[un])
        r[f"xmodal_{n}_seen"] = acc(headT(f(V.hidden(Xte[~un]))), yte[~un])
    # consolidation into V (text deleted afterwards), unlabelled images only
    pool = np.vstack([Xan, Xtr])
    for n, P in (("transplant", softmax(headT(pub(V.hidden(pool))))), ("self", softmax(V.forward(pool)))):
        m = V.copy()
        tr = DustTrainer(m, lambda o, c: soft_xent(o, c, reduce=False), lr=0.05, trainable=[1], rng=np.random.default_rng(seed + 5))
        rr = np.random.default_rng(seed + 6)
        for _ in range(600):
            j = rr.integers(0, len(pool), 64); tr.step(pool[j], P[j])
        r[f"consolidated_{n}_unseen"] = acc(m.forward(Xte[un]), yte[un]); r[f"consolidated_{n}_all"] = acc(m.forward(Xte), yte)
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time()
    res = {s: run_seed(s, D) for s in range(a.seeds)}
    S = summarise(res)
    for o in ("random_orthogonal", "shuffled_pairs", "lstsq"):
        S[f"DIFF_xmodal_procrustes_minus_{o}_unseen"] = paired(res, "xmodal_procrustes_unseen", f"xmodal_{o}_unseen")
    S["DIFF_consolidated_transplant_minus_self_unseen"] = paired(res, "consolidated_transplant_unseen", "consolidated_self_unseen")
    man = manifest("h6_crossmodal", "h6_image_symbolic_text", S, vars(a), t0,
                   ["Synthetic symbolic-text modality generated in code", "Anchor pairs use class identity of 0-6 images (paired data)",
                    "Teachers backprop-pretrained; consolidation forward-only"])
    (ROOT / "evidence" / "h6_crossmodal_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:50s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
