"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h1_infogap.py); adapted for PROMETHEAN-full.
H1 re-test: does Procrustes alignment matter when the donor holds information the recipient's input lacks?

sklearn digits, frozen splits from mvp.data(). Recipient B sees only the LEFT half of each image
(columns 0-3, 32 px); it is trained (backprop pretraining) on all classes from that view.
Donor conditions:
  complementary : A sees the RIGHT half (columns 4-7) -> information B lacks
  redundant     : A sees the LEFT half too (different init) -> no information gap (control)
Alignment maps donor hidden -> recipient hidden, fitted on the anchor split (paired images, no labels).

Arm Z (zero-shot, nothing trained): B's FROZEN head reads  h' = (1-g) h_B + g * map(h_A).
  maps: procrustes | random_orthogonal | shuffled_anchors | lstsq (unconstrained linear adapter,
  closed-form ridge on the same anchors). g chosen on VALIDATION from {0,.25,.5,.75,1}.
Arm T (trainable head, strictly forward-only, faithful Dust mode): head on [h_B, graft(h_A)].
  grafts: none | procrustes | random_orthogonal | raw (h_A concatenated unmapped).
  Data regimes: all training labels, and only 100 labelled examples (low data).
Strict forward-only applies to the heads; teachers A/B are backprop-pretrained.
"""
from __future__ import annotations
import argparse, json, hashlib, platform, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc
from promethean.core.nn import MLP, xent
from promethean.core import backprop
from promethean.alignment.procrustes import ProcrustesMap, PCA, random_orthogonal
from promethean.dust.reference import DustTrainer

L = np.array([r * 8 + c for r in range(8) for c in range(4)])
Rt = L + 4
K = 32


class LstsqMap:
    def __init__(self, ZA, ZB, lam=1e-2):
        self.ma, self.mb = ZA.mean(0), ZB.mean(0)
        X = ZA - self.ma
        self.W = np.linalg.solve(X.T @ X + lam * len(X) * np.eye(X.shape[1]), X.T @ (ZB - self.mb))

    def __call__(self, Z):
        return (Z - self.ma) @ self.W + self.mb


def dust_head(F, y, Fte, seed, steps=600):
    h = MLP([F.shape[1], 10], np.random.default_rng(seed + 7), scale=0.01)
    tr = DustTrainer(h, lambda o, c: xent(o, c, reduce=False), lr=0.05, rng=np.random.default_rng(seed + 8))
    r = np.random.default_rng(seed + 9)
    for _ in range(steps):
        j = r.integers(0, len(F), min(64, len(F)))
        tr.step(F[j], y[j])
    assert tr.backward_evals == 0
    return h.forward(Fte)


def run_seed(seed, D):
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xva, yva, Xte, yte, Xan = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte", "Xan"))
    B = backprop.train(MLP([32, 48, 10], np.random.default_rng(2000 + seed)), Xtr[:, L], ytr, epochs=40, rng=np.random.default_rng(seed + 1))
    hB = lambda X: B.hidden(X[:, L])
    headB = lambda H: H @ B.layers[1][0] + B.layers[1][1]
    r = {"B_left_only_test_acc": acc(B.forward(Xte[:, L]), yte)}
    low = rng.choice(len(Xtr), 100, replace=False)
    for cond, cols in (("complementary", Rt), ("redundant", L)):
        A = backprop.train(MLP([32, 64, 10], np.random.default_rng(1000 + seed)), Xtr[:, cols], ytr, epochs=40, rng=np.random.default_rng(seed))
        hA = lambda X, A=A, cols=cols: A.hidden(X[:, cols])
        r[f"{cond}_A_test_acc"] = acc(A.forward(Xte[:, cols]), yte)
        pro = ProcrustesMap.fit(hA(Xan), hB(Xan), k=K)
        rnd = ProcrustesMap.fit(hA(Xan), hB(Xan), k=K); rnd.R = random_orthogonal(K, rng)
        shf = ProcrustesMap.fit(hA(Xan), hB(Xan[rng.permutation(len(Xan))]), k=K)
        lsq = LstsqMap(hA(Xan), hB(Xan))
        # sanity: mixing with own (identity) map — PCA bottleneck only
        maps = {"procrustes": pro, "random_orthogonal": rnd, "shuffled_anchors": shf, "lstsq_adapter": lsq}
        for name, mp in maps.items():
            vals = {g: acc(headB((1 - g) * hB(Xva) + g * mp(hA(Xva))), yva) for g in (0.0, 0.25, 0.5, 0.75, 1.0)}
            g = max(vals, key=vals.get)
            r[f"{cond}_Z_{name}_gate"] = g
            r[f"{cond}_Z_{name}_test_acc"] = acc(headB((1 - g) * hB(Xte) + g * mp(hA(Xte))), yte)
            r[f"{cond}_Z_{name}_g1_test_acc"] = acc(headB(mp(hA(Xte))), yte)   # full replacement
            r[f"{cond}_Z_{name}_g05_test_acc"] = acc(headB(0.5 * hB(Xte) + 0.5 * mp(hA(Xte))), yte)
        feats = {"none": lambda X: hB(X),
                 "procrustes": lambda X: np.hstack([hB(X), pro(hA(X))]),
                 "random_orthogonal": lambda X: np.hstack([hB(X), rnd(hA(X))]),
                 "raw": lambda X: np.hstack([hB(X), hA(X)])}
        for name, f in feats.items():
            if cond == "redundant" and name == "raw":
                continue
            r[f"{cond}_T_{name}_full_test_acc"] = acc(dust_head(f(Xtr), ytr, f(Xte), seed), yte)
            r[f"{cond}_T_{name}_n100_test_acc"] = acc(dust_head(f(Xtr[low]), ytr[low], f(Xte), seed), yte)
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time(); res = {}
    for s in range(a.seeds):
        res[s] = run_seed(s, D); print("seed", s, "done", flush=True)
    summ = {}
    for k in res[0]:
        v = np.array([res[s][k] for s in res], float); n = len(v)
        summ[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if n > 1 else 0.0,
                   "ci95_halfwidth": float(1.96 * v.std(ddof=1) / np.sqrt(n)) if n > 1 else None, "n": n}
    # paired differences of interest
    for cond in ("complementary", "redundant"):
        for other in ("random_orthogonal", "shuffled_anchors", "lstsq_adapter"):
            d = np.array([res[s][f"{cond}_Z_procrustes_test_acc"] - res[s][f"{cond}_Z_{other}_test_acc"] for s in res])
            summ[f"DIFF_{cond}_Z_procrustes_minus_{other}"] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "ci95_halfwidth": float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), "n": len(d)}
        for reg in ("full", "n100"):
            for other in ("random_orthogonal", "none"):
                d = np.array([res[s][f"{cond}_T_procrustes_{reg}_test_acc"] - res[s][f"{cond}_T_{other}_{reg}_test_acc"] for s in res])
                summ[f"DIFF_{cond}_T_{reg}_procrustes_minus_{other}"] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "ci95_halfwidth": float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), "n": len(d)}
    manifest = {
        "experiment_id": f"promfull_h1_infogap_{hashlib.sha256(json.dumps(summ, sort_keys=True).encode()).hexdigest()[:12]}",
        "project_id": "PROMETHEAN-full", "programme": "shared",
        "repository_url": "local:PROMETHEAN-Antigravity-Prompt", "protocol": "h1_infogap",
        "architecture_identity": "promethean_numpy_mlp_split_view_regions", "dataset_identity": "sklearn.load_digits(left/right half views)",
        "training_config": vars(a), "random_seed": None, "runtime_tier": "pilot",
        "hardware_info": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "dependency_versions": {"numpy": np.__version__}, "status": "completed",
        "evaluation_metrics": {k: v["mean"] for k, v in summ.items()}, "statistical_results": summ,
        "wall_clock_seconds": time.time() - t0,
        "known_limitations": ["Toy dataset; split-view proxy for modality gap", "Teachers pretrained with backprop; heads trained with reduced-scale Dust port"],
        "evidence_quality": "reproducible_experiment",
    }
    (ROOT / "evidence" / "h1_infogap_results.json").write_text(json.dumps({"manifest": manifest, "per_seed": res}, indent=1, default=float))
    for k, v in summ.items():
        print(f"{k:60s} {v['mean']:.4f} ± {v['std']:.4f}")


if __name__ == "__main__":
    main()
