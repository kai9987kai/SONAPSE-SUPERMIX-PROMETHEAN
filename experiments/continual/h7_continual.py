"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h7_continual.py); adapted for PROMETHEAN-full.
H7: does continuous local plasticity + intermittent forward-only (Dust) optimisation improve
continual learning over the central bank's replicated winner (experience replay)?

Class-incremental split digits: 5 tasks {0,1},{2,3},...,{8,9}; one 10-way 64-64-10 network; every
arm uses the faithful Dust port, 300 steps/task, batch 64, identical forward budget per step.
Arms: finetune | replay (20/class buffer, half of each batch) | genreplay (per-class diagonal
Gaussian over pixels, central-bank C-V pilot winner) | rm_hebb (three-factor eligibility rule on
layer 0, M = clipped loss improvement vs running baseline) | oja (Oja on layer 0) |
replay+rm_hebb | replay+homeostatic.
Plasticity eta chosen on VALIDATION (selection seed 100) from {1e-3, 1e-2}. Test = frozen split.
Metrics: final avg accuracy (all 10 classes), mean forgetting, backward transfer.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc
from promethean.core.nn import MLP, xent
from promethean.dust.reference import DustTrainer
from promethean.plasticity.rules import EligibilityRule, oja, homeostatic_scale
from promethean.evidence.registry import summarise, paired, manifest

TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
STEPS, BS = 300, 64
LF = lambda o, c: xent(o, c, reduce=False)


def run(arm, seed, D, eta=1e-2, Xev=None, yev=None):
    Xtr, ytr = D["Xtr"], D["ytr"]
    Xev = D["Xte"] if Xev is None else Xev; yev = D["yte"] if yev is None else yev
    m = MLP([64, 64, 10], np.random.default_rng(700 + seed))
    tr = DustTrainer(m, LF, lr=0.05, rng=np.random.default_rng(seed + 701))
    rng = np.random.default_rng(seed + 702)
    buf_x, buf_y, gauss = [], [], {}
    elig = EligibilityRule(m.layers[0][0].shape, eta=eta)
    base = None
    R = np.zeros((5, 5))  # R[i, j] = acc on task j after training task i
    for ti, cls in enumerate(TASKS):
        idx = np.where(np.isin(ytr, cls))[0]
        for _ in range(STEPS):
            j = rng.choice(idx, BS)
            xb, yb = Xtr[j], ytr[j]
            if "replay" in arm and ti > 0:
                h = BS // 2
                if arm.startswith("genreplay"):
                    cs = rng.choice(list(gauss), h)
                    xr = np.stack([np.clip(gauss[c][0] + gauss[c][1] * rng.standard_normal(64), 0, 1) for c in cs])
                    yr = cs
                else:
                    k = rng.integers(0, len(buf_x), h); xr, yr = np.array(buf_x)[k], np.array(buf_y)[k]
                xb = np.vstack([xb[:BS - h], xr]); yb = np.concatenate([yb[:BS - h], yr])
            if "rm_hebb" in arm or "oja" in arm:
                _, acts, _ = m.forward(xb, return_all=True)
                l = LF(acts[-1], yb).mean()
                base = l if base is None else 0.9 * base + 0.1 * l
                if "rm_hebb" in arm:
                    m.layers[0][0] += elig(acts[0], acts[1], base - l, m.layers[0][0])
                else:
                    m.layers[0][0] += oja(acts[0], acts[1], m.layers[0][0], eta=eta)
            tr.step(xb, yb)
            if "homeostatic" in arm:
                m.layers[0][0] = homeostatic_scale(m.layers[0][0], m.hidden(xb), target=0.5, rate=0.01)
        for c in cls:  # memory after the task: 20 raw per class / Gaussian stats
            ci = np.where(ytr == c)[0]
            sel = rng.choice(ci, 20, replace=False)
            buf_x += list(Xtr[sel]); buf_y += [c] * 20
            gauss[c] = (Xtr[ci].mean(0), Xtr[ci].std(0))
        for tj, cj in enumerate(TASKS):
            mk = np.isin(yev, cj); R[ti, tj] = acc(m.forward(Xev[mk]), yev[mk])
    assert tr.backward_evals == 0
    final = acc(m.forward(Xev), yev)
    forget = float(np.mean([R[:4, j].max() - R[4, j] for j in range(4)]))
    bwt = float(np.mean([R[4, j] - R[j, j] for j in range(4)]))
    return final, forget, bwt


ARMS = ["finetune", "replay", "genreplay", "rm_hebb", "oja", "replay+rm_hebb", "replay+homeostatic"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    D = data(); t0 = time.time()
    eta = {}
    for arm in ARMS:
        if "rm_hebb" in arm or arm == "oja":
            v = {e: run(arm, 100, D, e, D["Xva"], D["yva"])[0] for e in (1e-3, 1e-2)}
            eta[arm] = max(v, key=v.get); print("select", arm, v, flush=True)
    res = {}
    for s in range(a.seeds):
        r = {}
        for arm in ARMS:
            f, fg, b = run(arm, s, D, eta.get(arm, 1e-2))
            r[f"{arm}_final_acc"], r[f"{arm}_forgetting"], r[f"{arm}_bwt"] = f, fg, b
        res[s] = r; print("seed", s, flush=True)
    S = summarise(res)
    for arm in ARMS:
        if arm != "replay":
            S[f"DIFF_{arm}_minus_replay_final_acc"] = paired(res, f"{arm}_final_acc", "replay_final_acc")
    man = manifest("h7_continual", "h7_continual_split_digits", S, {**vars(a), "eta": eta}, t0,
                   ["Class-incremental split digits, small MLP", "All arms trained by reduced-scale Dust port"])
    (ROOT / "evidence" / "h7_continual_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:45s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
