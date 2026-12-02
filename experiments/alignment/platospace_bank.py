"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/platospace_bank.py); adapted for PROMETHEAN-full.
PLATOSPACE on REAL central-bank checkpoints (SUPERMIX-Tether donor banks, seeds 101-108).

Three independently trained heterogeneous experts per bank (64-32 ReLU, 64-48 tanh, 64-64 GELU).
Anchors: Tether VALIDATION images (unlabelled). Evaluation: Tether TEST images (never seen by
donors or maps). For every ordered pair i->j: recipient j's own head decodes mapped i states.
Maps: pairwise published Procrustes (full width), pairwise PCA-k, pairwise whitened PCA-k,
GPA shared space (k), shared whitened, chain i->m->j (published), controls random orthogonal and
shuffled anchors. Diagnostics: mutual-kNN, RSA, bootstrap-anchor std of transfer (uncertainty).
"""
from __future__ import annotations
import argparse, json, sys, time, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from sklearn.datasets import load_digits
from adapters.supermix.tether_donors import load_bank, available_seeds
from promethean.alignment.procrustes import ProcrustesMap, SharedSpace, random_orthogonal, mutual_knn, rsa
from promethean.evidence.registry import summarise, paired, manifest

K = 24


def acc(L, y): return float((L.argmax(1) == y).mean())


def whitened_pair(Za, Zb, k):
    S = SharedSpace([Za, Zb], k, whiten=True)
    return lambda Z: S.map(0, 1, Z)


def run_seed(seed, X, y):
    E, sp, meta = load_bank(seed)
    an, te = X[sp["validation"]], X[sp["test"]]; yte = y[sp["test"]]
    H_an = [e.hidden(an) for e in E]; H_te = [e.hidden(te) for e in E]
    rng = np.random.default_rng(seed)
    r = {f"self_{e.act}": acc(e.forward(te), yte) for e in E}
    ss, ssw = SharedSpace(H_an, K), SharedSpace(H_an, K, whiten=True)
    r["gpa_residual"] = ss.residual
    for i, j in itertools.permutations(range(3), 2):
        t = f"{E[i].act}_to_{E[j].act}"
        pub = ProcrustesMap.fit_published(H_an[i], H_an[j])
        pk = ProcrustesMap.fit(H_an[i], H_an[j], k=K, scale_mode="norm_ratio")
        m = 3 - i - j
        chain = lambda Z: ProcrustesMap.fit_published(H_an[m], H_an[j])(ProcrustesMap.fit_published(H_an[i], H_an[m])(Z))
        rnd = ProcrustesMap.fit_published(H_an[i], H_an[j])
        q = max(H_an[i].shape[1], H_an[j].shape[1]); rnd.R = random_orthogonal(q, rng)[:H_an[i].shape[1], :H_an[j].shape[1]]
        shf = ProcrustesMap.fit_published(H_an[i], H_an[j][rng.permutation(len(an))])
        maps = {"pairwise_published": pub, f"pairwise_pca{K}": pk, f"pairwise_whitened{K}": whitened_pair(H_an[i], H_an[j], K),
                f"shared_gpa{K}": lambda Z: ss.map(i, j, Z), f"shared_gpa_whitened{K}": lambda Z: ssw.map(i, j, Z),
                "chain_published": chain, "random_orthogonal": rnd, "shuffled_anchors": shf}
        for n, f in maps.items():
            r[f"{t}_{n}"] = acc(E[j].head(f(H_te[i])), yte)
        r[f"{t}_mknn"] = mutual_knn(H_te[i], H_te[j])
        r[f"{t}_rsa"] = rsa(H_te[i], H_te[j])
        boots = []
        for _ in range(20):
            b = rng.integers(0, len(an), len(an))
            boots.append(acc(E[j].head(ProcrustesMap.fit_published(H_an[i][b], H_an[j][b])(H_te[i])), yte))
        r[f"{t}_bootstrap_std"] = float(np.std(boots))
    return r, meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=8); a = ap.parse_args()
    d = load_digits(); X = (d.data / 16.0).astype(np.float32).astype(np.float64); y = d.target
    t0 = time.time(); res, metas = {}, []
    for s in available_seeds()[:a.seeds]:
        res[s], m = run_seed(s, X, y); metas.append(m); print("bank", s, flush=True)
    keys = list(res)
    res = {i: res[k] for i, k in enumerate(keys)}
    S = summarise(res)
    methods = ["pairwise_published", f"pairwise_pca{K}", f"pairwise_whitened{K}", f"shared_gpa{K}", f"shared_gpa_whitened{K}", "chain_published", "random_orthogonal", "shuffled_anchors"]
    pairs = [k[: -len("_pairwise_published")] for k in res[0] if k.endswith("_pairwise_published")]
    for meth in methods:  # average over the 6 directed pairs per seed
        for s in res:
            res[s][f"AVG_{meth}"] = float(np.mean([res[s][f"{p}_{meth}"] for p in pairs]))
    for s in res:
        res[s]["AVG_self"] = float(np.mean([v for k, v in res[s].items() if k.startswith("self_")]))
    S = summarise(res)
    for meth in methods[1:]:
        S[f"DIFF_AVG_pairwise_published_minus_{meth}"] = paired(res, "AVG_pairwise_published", f"AVG_{meth}")
    man = manifest("platospace_bank", "platospace_central_bank", S, {**vars(a), "k": K, "checkpoints": metas}, t0,
                   ["Donors are SUPERMIX-Tether DonorBank experts (backprop-trained, MIT, commit 5edc921)",
                    "Single-hidden-layer experts: no layer search", "Evaluation on Tether test IDs only"])
    (ROOT / "evidence" / "platospace_bank_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        if k.startswith(("AVG", "DIFF", "gpa", "self")) or k.endswith(("mknn", "rsa", "bootstrap_std")):
            print(f"{k:55s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
