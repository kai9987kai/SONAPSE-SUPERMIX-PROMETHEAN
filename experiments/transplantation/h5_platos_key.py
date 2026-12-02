"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h5_platos_key.py); adapted for PROMETHEAN-full.
Plato's-Key-style reduced-scale reproduction + H5 (persistent transplantation after donor removal).

Setup = MVP E1: donor A (64-64-10, all classes), recipient B (64-48-10, classes 0-6 only), both
backprop-pretrained; anchors = mvp anchor split (unlabelled).

Part 1 (alignment variants, B->A transplant into A's head, unseen classes 7-9 and all classes):
  pca32_lsq (MVP), pca32_normratio, published (full width, semi-orthogonal, ||Z~B||/||Z~A||),
  controls: random orthogonal, shuffled anchors; ceiling: A self-swap through the same map family.
Part 2 (H5): consolidate the transplant into B's OWN parameters with strict forward-only Dust, using
  only unlabelled images (anchors + training images, labels never read), then delete A and the map
  and evaluate B alone on the frozen test split.
  teachers on unlabelled pool:
    transplant      : softmax(head_A(map_BA(h_B(x))))       [needs A's head + map, not A's encoder]
    random_transplant: same with random orthogonal R         (control)
    self            : softmax(B(x))                          (self-distillation control, no donor)
    donor_direct    : softmax(A(x))                          (ordinary distillation reference)
  update scopes: head only (B encoder frozen) and full B.
"""
from __future__ import annotations
import argparse, json, hashlib, platform, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc, KNOWN
from promethean.core.nn import MLP, soft_xent, softmax
from promethean.core import backprop
from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal
from promethean.dust.reference import DustTrainer


def consolidate(B, pool, P, trainable, seed, steps=600):
    m = B.copy()
    tr = DustTrainer(m, lambda o, c: soft_xent(o, c, reduce=False), lr=0.05, trainable=trainable,
                     rng=np.random.default_rng(seed + 31))
    r = np.random.default_rng(seed + 32)
    for _ in range(steps):
        j = r.integers(0, len(pool), 64)
        tr.step(pool[j], P[j])
    assert tr.backward_evals == 0
    return m


def run_seed(seed, D):
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte, Xan, Xva, yva = (D[k] for k in ("Xtr", "ytr", "Xte", "yte", "Xan", "Xva", "yva"))
    un = yte >= KNOWN
    A = backprop.train(MLP([64, 64, 10], np.random.default_rng(1000 + seed)), Xtr, ytr, epochs=40, rng=np.random.default_rng(seed))
    kb = ytr < KNOWN
    B = backprop.train(MLP([64, 48, 10], np.random.default_rng(2000 + seed)), Xtr[kb], ytr[kb], epochs=40, rng=np.random.default_rng(seed + 1))
    hA, hB = A.hidden, B.hidden
    headA = lambda H: H @ A.layers[1][0] + A.layers[1][1]
    r = {"B_alone_unseen": acc(B.forward(Xte[un]), yte[un]), "B_alone_all": acc(B.forward(Xte), yte)}
    maps = {
        "pca32_lsq": ProcrustesMap.fit(hB(Xan), hA(Xan), k=32, scale_mode="lsq"),
        "pca32_normratio": ProcrustesMap.fit(hB(Xan), hA(Xan), k=32, scale_mode="norm_ratio"),
        "published": ProcrustesMap.fit_published(hB(Xan), hA(Xan)),
    }
    rnd = ProcrustesMap.fit_published(hB(Xan), hA(Xan)); rnd.R = random_orthogonal(64, rng)[:48]
    maps["random_orthogonal"] = rnd
    maps["shuffled_anchors"] = ProcrustesMap.fit_published(hB(Xan), hA(Xan[rng.permutation(len(Xan))]))
    for n, mp in maps.items():
        r[f"P1_{n}_unseen"] = acc(headA(mp(hB(Xte[un]))), yte[un])
        r[f"P1_{n}_all"] = acc(headA(mp(hB(Xte))), yte)
        r[f"P1_{n}_scale"] = mp.s
    r["P1_selfswap_published_all"] = acc(headA(ProcrustesMap.fit_published(hA(Xan), hA(Xan))(hA(Xte))), yte)
    # ---- H5 ----
    pool = np.vstack([Xan, Xtr])   # unlabelled images; labels never used below
    pub = maps["published"]
    teachers = {
        "transplant": softmax(headA(pub(hB(pool)))),
        "random_transplant": softmax(headA(rnd(hB(pool)))),
        "self": softmax(B.forward(pool)),
        "donor_direct": softmax(A.forward(pool)),
    }
    for scope, trainable in (("head", [1]), ("full", [0, 1])):
        for tn, P in teachers.items():
            m = consolidate(B, pool, P, trainable, seed)
            r[f"H5_{scope}_{tn}_unseen"] = acc(m.forward(Xte[un]), yte[un])
            r[f"H5_{scope}_{tn}_all"] = acc(m.forward(Xte), yte)
            r[f"H5_{scope}_{tn}_known"] = acc(m.forward(Xte[~un]), yte[~un])
    del A, pub, maps, teachers   # donor removed; results above evaluate B copies alone
    return r


def summarise(res):
    S = {}
    for k in res[0]:
        v = np.array([res[s][k] for s in res], float); n = len(v)
        S[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "ci95_halfwidth": float(1.96 * v.std(ddof=1) / np.sqrt(n)), "n": n}
    return S


def paired(res, a, b):
    d = np.array([res[s][a] - res[s][b] for s in res])
    return {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "ci95_halfwidth": float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), "n": len(d), "n_positive": int((d > 0).sum())}


def manifest(name, protocol, S, args, t0, lim):
    return {"experiment_id": f"promfull_{name}_{hashlib.sha256(json.dumps(S, sort_keys=True).encode()).hexdigest()[:12]}",
            "project_id": "PROMETHEAN-full", "programme": "shared", "repository_url": "local:PROMETHEAN-Antigravity-Prompt",
            "protocol": protocol, "architecture_identity": "promethean_numpy_mlp_regions", "dataset_identity": "sklearn.load_digits",
            "training_config": args, "random_seed": None, "runtime_tier": "pilot",
            "hardware_info": {"platform": platform.platform(), "python": sys.version.split()[0]},
            "dependency_versions": {"numpy": np.__version__}, "status": "completed",
            "evaluation_metrics": {k: v["mean"] for k, v in S.items()}, "statistical_results": S,
            "wall_clock_seconds": time.time() - t0, "known_limitations": lim, "evidence_quality": "reproducible_experiment"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time()
    res = {s: run_seed(s, D) for s in range(a.seeds)}
    S = summarise(res)
    for scope in ("head", "full"):
        for c in ("random_transplant", "self", "donor_direct"):
            S[f"DIFF_H5_{scope}_transplant_minus_{c}_unseen"] = paired(res, f"H5_{scope}_transplant_unseen", f"H5_{scope}_{c}_unseen")
    for c in ("pca32_lsq", "pca32_normratio"):
        S[f"DIFF_P1_published_minus_{c}_unseen"] = paired(res, "P1_published_unseen", f"P1_{c}_unseen")
    m = manifest("h5_platoskey", "h5_platos_key", S, vars(a), t0,
                 ["Toy MLPs on 8x8 digits, not LLM factual recall", "Teachers backprop-pretrained; consolidation strictly forward-only (Dust ref)",
                  "Published scale orientation inferred (||Z~B||/||Z~A||)"])
    (ROOT / "evidence" / "h5_platoskey_results.json").write_text(json.dumps({"manifest": m, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:58s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
