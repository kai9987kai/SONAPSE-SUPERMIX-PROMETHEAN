"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/abj_table.py); adapted for PROMETHEAN-full.
§9 experimental programme: architectures A-J plus required ablations, on REAL central-bank donors.

Data: sklearn digits on the SUPERMIX-Tether split (train/val/test IDs from the checkpoint manifest).
Heterogeneous regions:
  L : left-half-view encoder (32 px -> 48 hidden), trained here on Tether-train (backprop pretraining)
  D : donor region = SUPERMIX-Tether GELU expert (64 -> 64, full image), loaded from the central bank
      [ablation `no_bank_reuse`: D replaced by a same-shape donor trained from scratch here]
Recipient task: 10-way classification of the FULL test image by a system that must use L.
Rows (all forward-only unless named BP/hybrid; 600 steps, batch 64):
  A  fixed 64-64-10 on full image, backprop
  B  same, Dust
  C  same, local plasticity only (three-factor eligibility rule, both layers; no Dust, no BP)
  D_adapter  frozen L + frozen D, learned linear adapter D->L space trained end-to-end through a
             Dust head (ordinary learned adapter; no closed-form alignment)
  E  frozen L + frozen L-head, Plato alignment D->L (published Procrustes), zero-shot gate on val
  F  E + Dust-trained head on [h_L, map(h_D)]
  G  F + local plasticity (eligibility rule on the head between Dust steps)
  H  G + accept/reject growth of the head (hidden layer 0 -> 16 units; accepted only if val improves)
  I  full: H, then distil into a standalone 64-24-10 student by Dust (donor + L removed), prune 25%
     (representation criterion on val) + forward-only recovery, int8 export -> evaluated standalone
  J  I with hybrid backprop (head and student trained with backprop instead of Dust)
Ablations: F_randomR, F_shuffled, F_nograft (h_L only), F_pulse, G_plasticity_only (no Dust),
  I_no_distill (student on labels only), I_no_prune, no_bank_reuse (F and I with scratch donor),
  param_matched (A-style 64-h-10 MLP with params matched to I's exported student, Dust).
Not applicable in this pipeline (documented, not faked): replay, recursion, imagination ablations.
"""
from __future__ import annotations
import argparse, json, sys, time, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from sklearn.datasets import load_digits
from adapters.supermix.tether_donors import load_bank, available_seeds
from promethean.core.nn import MLP, xent, softmax, soft_xent
from promethean.core import backprop
from promethean.dust.reference import DustTrainer
from promethean.alignment.procrustes import ProcrustesMap, random_orthogonal
from promethean.platograft.graft import PlatoGraft, knn_adjacency
from promethean.plasticity.rules import EligibilityRule
from promethean.morphogenesis.structural import prune
from promethean.compression.export import export_compact, load_compact, infer
from promethean.evaluation.data import LEFT
from promethean.evidence.registry import summarise, paired, manifest

STEPS = 600
LF = lambda o, c: xent(o, c, reduce=False)


def acc(Lg, y): return float((Lg.argmax(1) == y).mean())


def dust(m, X, ctx, steps=STEPS, seed=0, lf=LF, trainable=None, hook=None):
    tr = DustTrainer(m, lf, lr=0.05, rng=np.random.default_rng(seed), trainable=trainable)
    r = np.random.default_rng(seed + 1)
    for s in range(steps):
        j = r.integers(0, len(X), 64); tr.step(X[j], ctx[j])
        if hook:
            hook(m, X[j], ctx[j])
    assert tr.backward_evals == 0
    return m, tr.forward_evals


def eligibility_train(m, X, y, steps, seed, eta=1e-2):
    rules = [EligibilityRule(W.shape, eta=eta) for W, _ in m.layers]
    base = None; r = np.random.default_rng(seed)
    for _ in range(steps):
        j = r.integers(0, len(X), 64); _, acts, _ = m.forward(X[j], return_all=True)
        l = LF(acts[-1], y[j]).mean(); base = l if base is None else 0.9 * base + 0.1 * l
        for i, ru in enumerate(rules):
            post = acts[i + 1] if i < len(m.layers) - 1 else softmax(acts[i + 1])
            m.layers[i][0] += ru(acts[i], post, base - l, m.layers[i][0])
    return m


def plasticity_hook(rule, state):
    def h(m, xb, yb):
        _, acts, _ = m.forward(xb, return_all=True)
        l = LF(acts[-1], yb).mean(); state["b"] = l if state.get("b") is None else 0.9 * state["b"] + 0.1 * l
        m.layers[0][0] += rule(acts[0], softmax(acts[1]) if len(m.layers) == 1 else acts[1], state["b"] - l, m.layers[0][0])
    return h


def run_seed(bank_seed, X, y):
    E, sp, meta = load_bank(bank_seed)
    tr_i, va_i, te_i = sp["train"], sp["validation"], sp["test"]
    Xtr, ytr, Xva, yva, Xte, yte = X[tr_i], y[tr_i], X[va_i], y[va_i], X[te_i], y[te_i]
    s0 = int(bank_seed)
    r = {}
    # ---- A/B/C fixed network ----
    A = backprop.train(MLP([64, 64, 10], np.random.default_rng(s0)), Xtr, ytr, epochs=40, rng=np.random.default_rng(s0))
    r["A_fixed_backprop"] = acc(A.forward(Xte), yte)
    Bm, fe = dust(MLP([64, 64, 10], np.random.default_rng(s0)), Xtr, ytr, seed=s0)
    r["B_fixed_dust"] = acc(Bm.forward(Xte), yte); r["B_forward_evals"] = fe
    r["C_fixed_local_plasticity"] = acc(eligibility_train(MLP([64, 64, 10], np.random.default_rng(s0)), Xtr, ytr, STEPS, s0).forward(Xte), yte)
    # ---- heterogeneous regions ----
    Lreg = backprop.train(MLP([32, 48, 10], np.random.default_rng(s0 + 1)), Xtr[:, LEFT], ytr, epochs=40, rng=np.random.default_rng(s0 + 1))
    hL = lambda Z: Lreg.hidden(Z[:, LEFT]); headL = lambda H: H @ Lreg.layers[1][0] + Lreg.layers[1][1]
    r["L_alone"] = acc(Lreg.forward(Xte[:, LEFT]), yte)
    donors = {"bank": E[2].hidden}
    scratch = backprop.train(MLP([64, 64, 10], np.random.default_rng(s0 + 2)), Xtr, ytr, epochs=40, rng=np.random.default_rng(s0 + 2))
    donors["scratch"] = scratch.hidden
    r["donor_bank_alone"] = acc(E[2].forward(Xte), yte); r["donor_scratch_alone"] = acc(scratch.forward(Xte), yte)
    Xan = Xva  # anchors: unlabelled validation images (also used for gates; labels only for gate/selection)
    rng = np.random.default_rng(s0 + 3)
    for dn, hD in donors.items():
        tag = "" if dn == "bank" else "_no_bank_reuse"
        pub = ProcrustesMap.fit_published(hD(Xan), hL(Xan))
        rnd = ProcrustesMap.fit_published(hD(Xan), hL(Xan)); rnd.R = random_orthogonal(64, rng)[:, :48]
        shf = ProcrustesMap.fit_published(hD(Xan), hL(Xan)[rng.permutation(len(Xan))])
        # E: zero-shot into frozen L head
        def zs(mp):
            g = max((0.0, 0.25, 0.5, 0.75, 1.0), key=lambda g: acc(headL((1 - g) * hL(Xva) + g * mp(hD(Xva))), yva))
            return acc(headL((1 - g) * hL(Xte) + g * mp(hD(Xte))), yte)
        r[f"E_alignment_zeroshot{tag}"] = zs(pub)
        if dn == "bank":
            r["E_randomR_zeroshot"] = zs(rnd)
        adj = knn_adjacency(Lreg.layers[0][0], k=4)
        feats = {"F": lambda Z: np.hstack([hL(Z), pub(hD(Z))]),
                 "F_randomR": lambda Z: np.hstack([hL(Z), rnd(hD(Z))]),
                 "F_shuffled": lambda Z: np.hstack([hL(Z), shf(hD(Z))]),
                 "F_nograft": lambda Z: hL(Z),
                 "F_pulse": lambda Z: np.hstack([hL(Z), PlatoGraft(pub, pulse_steps=3, adjacency=adj)(hD(Z))])}
        if dn != "bank":
            feats = {"F": feats["F"]}
        for fn, f in feats.items():
            Ftr = f(Xtr)
            h, _ = dust(MLP([Ftr.shape[1], 10], np.random.default_rng(s0 + 4), scale=0.01), Ftr, ytr, seed=s0 + 5)
            r[f"{fn}_alignment_dust{tag}"] = acc(h.forward(f(Xte)), yte)
            if fn == "F":
                Fhead, Ff = h, f
        if dn == "bank":
            # D: ordinary learned adapter (linear 64->48 from donor, trained through a Dust head end-to-end)
            ad = MLP([64, 48], np.random.default_rng(s0 + 6), scale=0.01); hd = MLP([96, 10], np.random.default_rng(s0 + 4), scale=0.01)
            HDtr, HLtr = hD(Xtr), hL(Xtr)
            joint = MLP.__new__(MLP); joint.layers = ad.layers + hd.layers
            def jf(Z): return Z
            def lf_joint(o, idx):
                return LF(np.hstack([HLtr[idx], o]) @ hd.layers[0][0] + hd.layers[0][1], ytr[idx])
            trA = DustTrainer(ad, lf_joint, lr=0.05, sigma_head=0.2, rng=np.random.default_rng(s0 + 7))
            def lf_head(o, idx): return LF(o, ytr[idx])
            trH = DustTrainer(hd, lf_head, lr=0.05, rng=np.random.default_rng(s0 + 8))
            rr = np.random.default_rng(s0 + 9)
            for _ in range(STEPS):
                j = rr.integers(0, len(Xtr), 64)
                trA.step(HDtr[j], j)
                trH.step(np.hstack([HLtr[j], ad.forward(HDtr[j])]), j)
            r["D_learned_adapter_dust"] = acc(hd.forward(np.hstack([hL(Xte), ad.forward(hD(Xte))])), yte)
            # G: F + plasticity ; G_plasticity_only: plasticity without Dust
            Ftr = Ff(Xtr)
            rule = EligibilityRule((Ftr.shape[1], 10), eta=1e-3)
            hG, _ = dust(MLP([Ftr.shape[1], 10], np.random.default_rng(s0 + 4), scale=0.01), Ftr, ytr, seed=s0 + 5, hook=plasticity_hook(rule, {}))
            r["G_align_dust_plasticity"] = acc(hG.forward(Ff(Xte)), yte)
            r["G_plasticity_only"] = acc(eligibility_train(MLP([Ftr.shape[1], 10], np.random.default_rng(s0 + 4), scale=0.01), Ftr, ytr, STEPS, s0 + 5).forward(Ff(Xte)), yte)
            # H: + accept/reject growth (insert a 16-unit hidden layer; keep only if val improves)
            hH, _ = dust(MLP([Ftr.shape[1], 16, 10], np.random.default_rng(s0 + 10)), Ftr, ytr, seed=s0 + 11, hook=None)
            grown_better = acc(hH.forward(Ff(Xva)), yva) > acc(hG.forward(Ff(Xva)), yva) + 0.005
            Hsys = hH if grown_better else hG
            r["H_growth_accepted"] = float(grown_better)
            r["H_align_dust_plasticity_growth"] = acc(Hsys.forward(Ff(Xte)), yte)
            # I: distil into standalone student (donor & L removed), prune, recover, int8
            pool = Xtr
            P = softmax(Hsys.forward(Ff(pool)) / 2.0); T = 0.5 * P + 0.5 * np.eye(10)[ytr]
            def make_I(distill=True, do_prune=True, hybrid=False):
                st = MLP([64, 24, 10], np.random.default_rng(s0 + 12))
                tgt = T if distill else np.eye(10)[ytr]
                if hybrid:
                    st = backprop.train(st, pool, None, epochs=40, target_p=tgt, rng=np.random.default_rng(s0))
                else:
                    st, _ = dust(st, pool, tgt, seed=s0 + 13, lf=lambda o, c: soft_xent(o, c, reduce=False))
                if do_prune:
                    st = prune(st, Xva, 0, 0.25, "representation")
                    if hybrid:
                        st = backprop.train(st, pool, None, epochs=10, target_p=tgt, rng=np.random.default_rng(s0))
                    else:
                        st, _ = dust(st, pool, tgt, steps=150, seed=s0 + 14, lf=lambda o, c: soft_xent(o, c, reduce=False))
                with tempfile.TemporaryDirectory() as d:
                    info = export_compact(st, Path(d) / "s.npz", bits=8)
                    a8 = acc(infer(load_compact(Path(d) / "s.npz"), Xte), yte)
                return a8, info["total_file_bytes"], st.n_params()
            r["I_full_standalone_int8"], r["I_bytes"], r["I_params"] = make_I()
            r["I_no_distill"] = make_I(distill=False)[0]
            r["I_no_prune"] = make_I(do_prune=False)[0]
            r["J_hybrid_backprop_standalone_int8"] = make_I(hybrid=True)[0]
            hJ = backprop.train(MLP([Ftr.shape[1], 10], np.random.default_rng(s0 + 4), scale=0.01), Ftr, ytr, epochs=40)
            r["J_hybrid_backprop_head"] = acc(hJ.forward(Ff(Xte)), yte)
            # parameter-matched conventional network (same params as I's student), Dust
            hm = max(1, int(round((r["I_params"] - 10) / (64 + 1 + 10))))
            pm, _ = dust(MLP([64, hm, 10], np.random.default_rng(s0 + 15)), Xtr, ytr, seed=s0 + 16)
            r["param_matched_dust"] = acc(pm.forward(Xte), yte); r["param_matched_hidden"] = hm
        else:
            r["F_alignment_dust_no_bank_reuse"] = r.pop("F_alignment_dust_no_bank_reuse")
    return r, meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    d = load_digits(); X = d.data / 16.0; y = d.target
    t0 = time.time(); res, metas = {}, []
    for i, s in enumerate(available_seeds()[:a.seeds]):
        res[i], m = run_seed(s, X, y); metas.append(m); print("bank", s, flush=True)
    S = summarise(res)
    C = [("F_alignment_dust", "F_randomR_alignment_dust"), ("F_alignment_dust", "F_shuffled_alignment_dust"),
         ("F_alignment_dust", "F_nograft_alignment_dust"), ("F_alignment_dust", "F_pulse_alignment_dust"),
         ("F_alignment_dust", "D_learned_adapter_dust"), ("G_align_dust_plasticity", "F_alignment_dust"),
         ("G_align_dust_plasticity", "G_plasticity_only"), ("H_align_dust_plasticity_growth", "G_align_dust_plasticity"),
         ("I_full_standalone_int8", "I_no_distill"), ("I_full_standalone_int8", "I_no_prune"),
         ("I_full_standalone_int8", "param_matched_dust"), ("I_full_standalone_int8", "B_fixed_dust"),
         ("F_alignment_dust", "F_alignment_dust_no_bank_reuse"), ("E_alignment_zeroshot", "E_randomR_zeroshot"),
         ("E_alignment_zeroshot", "E_alignment_zeroshot_no_bank_reuse"), ("B_fixed_dust", "A_fixed_backprop"),
         ("J_hybrid_backprop_standalone_int8", "I_full_standalone_int8")]
    for x, z in C:
        S[f"DIFF_{x}__minus__{z}"] = paired(res, x, z)
    man = manifest("abj_table", "abj_programme_tether_split", S, {**vars(a), "checkpoints": metas}, t0,
                   ["Toy digits; donor = SUPERMIX-Tether GELU expert", "Replay/recursion/imagination ablations not applicable to this pipeline",
                    "Single-hyperparameter settings (lr 0.05 Dust), no per-arm tuning"])
    (ROOT / "evidence" / "abj_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:75s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
