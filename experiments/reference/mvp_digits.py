"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/mvp.py); adapted for PROMETHEAN-full.
PROMETHEAN minimum viable experiment (Section 18), sklearn `digits` (8x8, 1797 images, bundled).

Donor A: MLP 64-64-10 trained (backprop) on all 10 classes.
Recipient B: MLP 64-48-10 trained (backprop) on classes 0-6 ONLY, different seed.
E1  Plato's-Key-style hidden-state transplantation A<->B with Procrustes fitted on separate anchors.
E2  Graft A->B space + recipient head trained STRICTLY forward-only (activation perturbation).
E3  Distil grafted system into standalone student (forward-only), with accept/reject growth;
    donor removed before evaluation. Parameter-matched backprop + no-distillation baselines.
E4  Pruning comparison (magnitude/random/activation/representation-aware) + forward-only recovery.
E5  Int8 export + standalone inference.
Teachers A/B use backprop (pretraining); all PROMETHEAN student/head updates are forward-only
unless the arm is explicitly labelled `backprop`.
"""
from __future__ import annotations
import argparse, json, platform, sys, time, hashlib
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.core.nn import MLP, xent, soft_xent, softmax
from promethean.core import backprop
from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal, mutual_knn, cosine
from promethean.dust.nodepert import ForwardOnlyTrainer
from promethean.dust.reference import DustTrainer
OPT = {'mode': 'nodepert', 'dust_lr': 0.05}  # 'dust' = faithful reference mode (dust_ref.py)
from promethean.platograft.graft import PlatoGraft, knn_adjacency
from promethean.morphogenesis.structural import grow, prune
from promethean.compression.export import export_int8, load_int8, infer

KNOWN = 7  # recipient sees classes 0..6


def acc(logits, y):
    return float((logits.argmax(1) == y).mean())


def data(split_seed=0):
    d = load_digits()
    X = (d.data / 16.0).astype(np.float64); y = d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=split_seed, stratify=y)  # frozen test
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, random_state=split_seed, stratify=ytr)
    Xtr, Xan, ytr, yan = train_test_split(Xtr, ytr, test_size=0.25, random_state=split_seed, stratify=ytr)
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte, Xan=Xan)


def fo_train(model, X, y_or_p, steps, rng, trainable=None, lr=0.01, soft=False, bs=64, n_pert=8):
    lf = (lambda o, c: soft_xent(o, c, reduce=False)) if soft else (lambda o, c: xent(o, c, reduce=False))
    if OPT['mode'] == 'dust':  # matched forward budget: K=16 draws/layer/step vs 2*8 antithetic
        tr = DustTrainer(model, lf, lr=OPT['dust_lr'], K=2 * n_pert, nrep=2 * n_pert, trainable=trainable, rng=rng)
    else:
        tr = ForwardOnlyTrainer(model, lf, lr=lr, n_pert=n_pert, trainable=trainable, rng=rng)
    for _ in range(steps):
        j = rng.integers(0, len(X), bs)
        tr.step(X[j], y_or_p[j])
    return tr


class Head:
    """Wraps a single-layer region taking a feature vector."""
    def __init__(self, din, rng):
        self.m = MLP([din, 10], rng, scale=0.01)


def run_seed(seed, D, quick=False):
    S = 150 if quick else 600
    rng = np.random.default_rng(seed)
    r = {}
    Xtr, ytr, Xva, yva, Xte, yte, Xan = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte", "Xan"))
    unseen = yte >= KNOWN
    # ---- teachers (backprop pretraining, independent seeds) ----
    A = backprop.train(MLP([64, 64, 10], np.random.default_rng(1000 + seed)), Xtr, ytr, epochs=40, rng=np.random.default_rng(seed))
    kb = ytr < KNOWN
    B = backprop.train(MLP([64, 48, 10], np.random.default_rng(2000 + seed)), Xtr[kb], ytr[kb], epochs=40, rng=np.random.default_rng(seed + 1))
    r["A_test_acc"] = acc(A.forward(Xte), yte)
    r["B_test_acc"] = acc(B.forward(Xte), yte)
    r["B_unseen_acc"] = acc(B.forward(Xte[unseen]), yte[unseen])
    hA = lambda X: A.hidden(X); hB = lambda X: B.hidden(X)
    headA = lambda H: H @ A.layers[1][0] + A.layers[1][1]
    headB = lambda H: H @ B.layers[1][0] + B.layers[1][1]
    # ---- E1 alignment (anchors disjoint from test) ----
    k = 32
    t0 = time.time()
    mAB = ProcrustesMap.fit(hA(Xan), hB(Xan), k=k, topology_signature=B.signature())
    mBA = ProcrustesMap.fit(hB(Xan), hA(Xan), k=k, topology_signature=A.signature())
    r["align_fit_seconds"] = time.time() - t0
    r["mutual_knn_test"] = mutual_knn(hA(Xte), hB(Xte))
    r["mutual_knn_random_pairing"] = mutual_knn(hA(Xte), hB(Xte[rng.permutation(len(Xte))]))
    r["recon_cosine_A_to_B_test"] = cosine(mAB(hA(Xte)), hB(Xte))
    # self-swap ceilings (PCA-k bottleneck only)
    selfA = ProcrustesMap.fit(hA(Xan), hA(Xan), k=k)
    r["E1_selfswap_A_acc"] = acc(headA(selfA(hA(Xte))), yte)
    # B -> A: recipient-A head reads transplanted B states (can A decode B's knowledge?)
    r["E1_B_to_A_acc"] = acc(headA(mBA(hB(Xte))), yte)
    r["E1_B_to_A_unseen_acc"] = acc(headA(mBA(hB(Xte[unseen]))), yte[unseen])
    # A -> B: B head reads A states. B's head never trained on 7-9 -> expected failure on unseen
    r["E1_A_to_B_acc"] = acc(headB(mAB(hA(Xte))), yte)
    r["E1_A_to_B_unseen_acc"] = acc(headB(mAB(hA(Xte[unseen]))), yte[unseen])
    # controls
    rnd = ProcrustesMap.fit(hB(Xan), hA(Xan), k=k); rnd.R = random_orthogonal(k, rng)
    r["E1_B_to_A_randomR_acc"] = acc(headA(rnd(hB(Xte))), yte)
    shuf = ProcrustesMap.fit(hB(Xan), hA(Xan[rng.permutation(len(Xan))]), k=k)
    r["E1_B_to_A_shuffled_anchor_acc"] = acc(headA(shuf(hB(Xte))), yte)
    # ---- E2 graft + forward-only recipient head ----
    # Recipient = B's frozen encoder. Feature for head: [hB, graft(hA -> B space)].
    A_adj = knn_adjacency(B.layers[0][0], k=4)
    arms = {
        "no_graft": lambda X: hB(X),
        "procrustes_graft": lambda X: np.hstack([hB(X), PlatoGraft(mAB)(hA(X))]),
        "procrustes_graft_pulse": lambda X: np.hstack([hB(X), PlatoGraft(mAB, pulse_steps=3, adjacency=A_adj)(hA(X))]),
        "random_orthogonal_graft": lambda X: np.hstack([hB(X), PlatoGraft(rnd_ab)(hA(X))]),
    }
    rnd_ab = ProcrustesMap.fit(hA(Xan), hB(Xan), k=k); rnd_ab.R = random_orthogonal(k, rng)
    graft_heads = {}
    for name, feat in arms.items():
        Ftr = feat(Xtr)
        h = MLP([Ftr.shape[1], 10], np.random.default_rng(seed + 7), scale=0.01)
        tr = fo_train(h, Ftr, ytr, S, np.random.default_rng(seed + 8), lr=0.02)
        r[f"E2_{name}_FO_test_acc"] = acc(h.forward(feat(Xte)), yte)
        r[f"E2_{name}_FO_unseen_acc"] = acc(h.forward(feat(Xte[unseen])), yte[unseen])
        r[f"E2_{name}_forward_evals"] = tr.forward_evals
        graft_heads[name] = (h, feat)
    # learned linear adapter baseline (backprop-trained head on concatenation w/ adapter-free graft)
    hb = backprop.train(MLP([96, 10], np.random.default_rng(seed + 7), scale=0.01), arms["procrustes_graft"](Xtr), ytr, epochs=40)
    r["E2_procrustes_graft_BACKPROP_head_test_acc"] = acc(hb.forward(arms["procrustes_graft"](Xte)), yte)
    # ---- E3 standalone student via forward-only distillation, donor removed ----
    th, tf = graft_heads["procrustes_graft"]
    P = softmax(th.forward(tf(Xtr)) / 2.0)          # teacher soft targets (T=2)
    T = 0.5 * P + 0.5 * np.eye(10)[ytr]               # mixed with labels
    def student(h0):
        return MLP([64, h0, 10], np.random.default_rng(seed + 11))
    # (a) FO distillation with accept/reject growth
    st = student(16); grng = np.random.default_rng(seed + 12)
    growth_log = []
    fo_train(st, Xtr, T, S // 2, grng, soft=True, lr=0.01)
    for _ in range(3):
        base = acc(st.forward(Xva), yva)
        cand = grow(st.copy(), 0, 8, grng)
        fo_train(cand, Xtr, T, S // 4, np.random.default_rng(grng.integers(1 << 31)), soft=True, lr=0.01)
        ctrl = st.copy()
        fo_train(ctrl, Xtr, T, S // 4, np.random.default_rng(grng.integers(1 << 31)), soft=True, lr=0.01)
        a_c, a_n = acc(cand.forward(Xva), yva), acc(ctrl.forward(Xva), yva)
        accept = a_c > a_n + 0.005
        growth_log.append({"hidden_before": st.sizes[1], "val_grow": a_c, "val_nogrow": a_n, "accepted": bool(accept)})
        st = cand if accept else ctrl
    r["E3_growth_log"] = growth_log
    del th, tf, A  # donor removed; student evaluated alone
    r["E3_student_FO_distill_growth_test_acc"] = acc(st.forward(Xte), yte)
    r["E3_student_hidden"] = st.sizes[1]
    r["E3_student_params"] = st.n_params()
    h_final = st.sizes[1]
    budget = S // 2 + 3 * S // 4  # matched step count to the accepted path
    s2 = student(h_final); fo_train(s2, Xtr, ytr, budget, np.random.default_rng(seed + 13), lr=0.01)
    r["E3_student_FO_labels_only_test_acc"] = acc(s2.forward(Xte), yte)
    s3 = student(h_final); fo_train(s3, Xtr, T, budget, np.random.default_rng(seed + 14), soft=True, lr=0.01)
    r["E3_student_FO_distill_fixed_test_acc"] = acc(s3.forward(Xte), yte)
    s4 = backprop.train(student(h_final), Xtr, ytr, epochs=40)
    r["E3_student_BACKPROP_labels_test_acc"] = acc(s4.forward(Xte), yte)
    # ---- E4 pruning 40% of hidden units, val used for scoring (no test leakage) ----
    for meth in ("magnitude", "random", "activation", "representation"):
        p = prune(st, Xva, 0, 0.4, meth, np.random.default_rng(seed + 15))
        r[f"E4_prune40_{meth}_test_acc"] = acc(p.forward(Xte), yte)
        if meth in ("magnitude", "representation"):
            fo_train(p, Xtr, T, S // 4, np.random.default_rng(seed + 16), soft=True, lr=0.005)
            r[f"E4_prune40_{meth}_recovered_test_acc"] = acc(p.forward(Xte), yte)
            if meth == "representation":
                pruned = p
    # ---- E5 export ----
    out = ROOT / "checkpoints" / f"promethean_seed_nano{'_dust' if OPT['mode'] == 'dust' else ''}_s{seed}.npz"
    info = export_int8(pruned, out, {"arch": pruned.sizes, "seed": seed, "dataset": "sklearn_digits"})
    r["E5_export_bytes"] = info["bytes"]; r["E5_export_sha256"] = info["sha256"]
    r["E5_standalone_int8_test_acc"] = acc(infer(load_int8(out), Xte), yte)
    r["E5_float_test_acc"] = acc(pruned.forward(Xte), yte)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--optimizer", choices=["nodepert", "dust"], default="nodepert")
    a = ap.parse_args()
    OPT['mode'] = a.optimizer
    D = data()
    t0 = time.time()
    results = {}
    for s in range(a.seeds):
        ts = time.time()
        results[s] = run_seed(s, D, a.quick)
        print(f"seed {s} done in {time.time()-ts:.1f}s", flush=True)
    keys = [k for k, v in results[0].items() if isinstance(v, (int, float))]
    summary = {}
    for k in keys:
        v = np.array([results[s][k] for s in results], float)
        n = len(v)
        summary[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if n > 1 else 0.0,
                      "ci95_halfwidth": float(1.96 * v.std(ddof=1) / np.sqrt(n)) if n > 1 else None, "n": n}
    manifest = {  # field names follow nexus_research.schemas.ExperimentManifest
        "experiment_id": f"promfull_mvp_{hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()[:12]}",
        "project_id": "PROMETHEAN-full", "programme": "shared",
        "repository_url": "local:PROMETHEAN-Antigravity-Prompt", "protocol": ("mvp_quick" if a.quick else "mvp") + ("_dustref" if a.optimizer == "dust" else ""),
        "architecture_identity": "promethean_mvp_numpy_mlp_regions", "dataset_identity": "sklearn.load_digits",
        "training_config": vars(a), "random_seed": None, "runtime_tier": "smoke" if a.quick else "pilot",
        "hardware_info": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "dependency_versions": {"numpy": np.__version__}, "status": "completed",
        "evaluation_metrics": {k: v["mean"] for k, v in summary.items()},
        "statistical_results": summary, "wall_clock_seconds": time.time() - t0,
        "known_limitations": (["Faithful reduced-scale Dust estimator port (dust_ref.py); transformer-specific parts not reproduced; lr 0.05 chosen on validation seed 0"] if a.optimizer == "dust" else ["Dust estimator is simplified node-perturbation, not faithful reproduction"]) + [
                              "Toy dataset (8x8 digits); single modality", "Teachers pretrained with backprop"],
        "evidence_quality": "reproducible_experiment",
    }
    tag = ("quick" if a.quick else "full") + ("_dust" if a.optimizer == "dust" else "")
    (ROOT / "evidence" / f"mvp_{tag}_results.json").write_text(json.dumps({"manifest": manifest, "per_seed": results}, indent=1, default=float))
    print(json.dumps({k: (round(v["mean"], 4), round(v["std"], 4)) for k, v in summary.items()}, indent=0))


if __name__ == "__main__":
    main()
