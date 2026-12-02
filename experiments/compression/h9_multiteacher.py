"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h9_multiteacher.py); adapted for PROMETHEAN-full.
H9 + KNOWLEDGECORE + compression on REAL central-bank teachers (SUPERMIX-Tether donor banks).

Teachers: the 3 heterogeneous experts of each Tether bank (seeds 101-108; backprop-pretrained by
SUPERMIX-Tether). Student: 64-16-10 (8.9x fewer params than the 3 teachers together), trained with
the faithful Dust port only (strict forward-only), 600 steps, on Tether TRAIN images; evaluated on
Tether TEST images (never seen by teachers or student).
Regimes: full labels | 100 labels + unlabelled remainder (teacher signal only on unlabelled).
Arms (KNOWLEDGECORE CompositeLoss, per-example):
  labels_only                         (parameter-matched conventional baseline)
  best_single_teacher                 (teacher chosen on Tether VALIDATION)
  multi_mean                          (uniform mixture of the 3 teachers)
  multi_consensus_weighted            (confidence-weighted mixture x agreement weight; label gate
                                       where a label exists)
Also: backprop labels_only (hybrid/BP reference, reported separately).
Compression of the multi_consensus_weighted student: int8, int4, int8+rank-8, int4+rank-8 —
total file bytes, breakdown, test accuracy of the standalone dequantised model, peak RAM (tracemalloc).
"""
from __future__ import annotations
import argparse, json, sys, time, tempfile, tracemalloc
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from sklearn.datasets import load_digits
from adapters.supermix.tether_donors import load_bank, available_seeds
from promethean.core.nn import MLP, softmax
from promethean.dust.reference import DustTrainer
from promethean.distillation.composite import CompositeLoss, consensus
from promethean.core import backprop
from promethean.compression.export import export_compact, load_compact, infer
from promethean.evidence.registry import summarise, paired, manifest


def acc(L, y): return float((L.argmax(1) == y).mean())


def train_student(X, ctx_all, loss, seed, steps=600):
    m = MLP([64, 16, 10], np.random.default_rng(seed + 50))
    def lf(o, idx):
        return loss(o, {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(X) else v) for k, v in ctx_all.items()})
    tr = DustTrainer(m, lf, lr=0.05, rng=np.random.default_rng(seed + 51))
    r = np.random.default_rng(seed + 52)
    for _ in range(steps):
        j = r.integers(0, len(X), 64); tr.step(X[j], j)
    assert tr.backward_evals == 0
    return m


def run_seed(seed, X, y):
    E, sp, meta = load_bank(seed)
    Xtr, ytr = X[sp["train"]], y[sp["train"]]; Xva, yva = X[sp["validation"]], y[sp["validation"]]
    Xte, yte = X[sp["test"]], y[sp["test"]]
    P = np.stack([softmax(e.forward(Xtr)) for e in E])
    r = {f"teacher_{e.act}_test": acc(e.forward(Xte), yte) for e in E}
    r["teacher_params_total"] = int(sum(e.W1.size + e.b1.size + e.W2.size + e.b2.size for e in E))
    best = int(np.argmax([acc(e.forward(Xva), yva) for e in E]))
    rng = np.random.default_rng(seed)
    out_student = None
    for regime in ("full", "n100"):
        lab = np.ones(len(Xtr), bool)
        if regime == "n100":
            lab[:] = False; lab[rng.choice(len(Xtr), 100, replace=False)] = True
        ymask = np.where(lab, ytr, -1)
        M_w, agree = consensus(P, y=None)
        agree_gated = np.where(lab, agree * (M_w.argmax(1) == ytr), agree)
        arms = {
            "labels_only": (CompositeLoss(1, 0), {"y": ytr}, lab),
            "best_single_teacher": (CompositeLoss(1, 1), {"y": ytr, "teacher_p": P[best]}, None),
            "multi_mean": (CompositeLoss(1, 1), {"y": ytr, "teacher_p": P.mean(0)}, None),
            "multi_consensus_weighted": (CompositeLoss(1, 1), {"y": ytr, "teacher_p": M_w, "weight": agree_gated}, None),
        }
        for name, (L, ctx, only) in arms.items():
            base_task = L.c["task"]
            def loss(o, c, L=L):
                yy = c["y"]; lm = c["labmask"]
                tot = np.zeros(len(o))
                if base_task:
                    Lt = CompositeLoss(1, 0, normalise=False)
                    lt = Lt(o, {"y": yy}) * lm
                    tot += lt
                if L.c["distill"]:
                    Ld = CompositeLoss(0, 1, normalise=False)
                    tot += Ld(o, {k: c[k] for k in ("teacher_p", "weight") if k in c})
                return tot
            ctx2 = {**ctx, "labmask": lab.astype(float)}
            if only is not None:   # labels-only trains on labelled examples only
                idx = np.where(only)[0]
                m = train_student(Xtr[idx], {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in ctx2.items()}, loss, seed)
            else:
                m = train_student(Xtr, ctx2, loss, seed)
            r[f"{regime}_{name}_test"] = acc(m.forward(Xte), yte)
            if regime == "full" and name == "multi_consensus_weighted":
                out_student = m
        idx = np.where(lab)[0]
        bp = backprop.train(MLP([64, 16, 10], np.random.default_rng(seed + 50)), Xtr[idx], ytr[idx], epochs=40, rng=np.random.default_rng(seed))
        r[f"{regime}_BACKPROP_labels_only_test"] = acc(bp.forward(Xte), yte)
    r["student_params"] = out_student.n_params()
    r["float_test"] = acc(out_student.forward(Xte), yte)
    with tempfile.TemporaryDirectory() as d:
        for bits in (8, 4):
            for rank in (None, 8):
                t = f"int{bits}" + (f"_r{rank}" if rank else "")
                p = Path(d) / f"{t}.npz"
                info = export_compact(out_student, p, bits=bits, rank=rank, meta={"teachers": "tether", "seed": seed})
                tracemalloc.start()
                L = load_compact(p); pred = infer(L, Xte.astype(np.float32))
                _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
                r[f"export_{t}_bytes"] = info["total_file_bytes"]; r[f"export_{t}_weight_bytes"] = info["weight_bytes_raw"]
                r[f"export_{t}_quantmeta_bytes"] = info["quant_meta_bytes_raw"]; r[f"export_{t}_topology_bytes"] = info["topology_json_bytes"]
                r[f"export_{t}_test"] = acc(pred, yte); r[f"export_{t}_peak_ram_bytes_infer_{len(Xte)}"] = peak
    return r, meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=8); a = ap.parse_args()
    d = load_digits(); X = (d.data / 16.0); y = d.target
    t0 = time.time(); res, metas = {}, []
    for i, s in enumerate(available_seeds()[:a.seeds]):
        res[i], m = run_seed(s, X, y); metas.append(m); print("bank", s, flush=True)
    S = summarise(res)
    for regime in ("full", "n100"):
        for o in ("labels_only", "best_single_teacher", "multi_mean"):
            S[f"DIFF_{regime}_consensus_minus_{o}"] = paired(res, f"{regime}_multi_consensus_weighted_test", f"{regime}_{o}_test")
    man = manifest("h9_multiteacher", "h9_multiteacher_tether_bank", S, {**vars(a), "checkpoints": metas}, t0,
                   ["Teachers = SUPERMIX-Tether DonorBank experts (MIT, 5edc921)", "Student trained with reduced-scale Dust port",
                    "Peak RAM = tracemalloc Python-heap peak during load+inference, not process RSS"])
    (ROOT / "evidence" / "h9_multiteacher_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:55s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
