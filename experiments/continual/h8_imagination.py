"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file experiments/h8_imagination.py); adapted for PROMETHEAN-full.
H8 / ONEIRICCORE: does internal simulation (Dyna-style imagined replay over a learned model)
improve planning/sample efficiency at MATCHED real environment steps?

10 random 8x8 mazes per seed x 5 seeds; deterministic and slippery (slip 0.2) dynamics.
Arms: q (no imagination) | dyna10 | dyna10_corrupt30 (30% wrong model entries; mirrors the central
bank's ONEIRIS pilot where imagination hurt) | q_matched_updates (Q-learning given 11x more
updates by replaying REAL transitions only = experience replay, matched update count to dyna10).
Real env-step budgets: 300, 1000, 3000. DV: greedy success rate from every free start cell.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.imagination.gridworld import GridWorld, QAgent, DynaAgent, run_agent, evaluate
from promethean.evidence.registry import summarise, paired, manifest


class ReplayQ(DynaAgent):
    """Experience replay of exact real transitions (no model generalisation, no corruption)."""
    def observe(self, si, a, r, sj, done):
        self.update(si, a, r, sj, done)
        self.model.setdefault("buf", []).append((si, a, r, sj, done))
        buf = self.model["buf"]
        for _ in range(self.n_imagine):
            self.update(*buf[self.rng.integers(len(buf))])


ARMS = {"q": lambda n, r: QAgent(n, r), "dyna10": lambda n, r: DynaAgent(n, r, 10),
        "dyna10_corrupt30": lambda n, r: DynaAgent(n, r, 10, corrupt=0.3),
        "replay10": lambda n, r: ReplayQ(n, r, 10)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    t0 = time.time(); res = {}
    for s in range(a.seeds):
        r = {}
        for slip in (0.0, 0.2):
            for budget in (300, 1000, 3000):
                vals = {k: [] for k in ARMS}
                for maze in range(10):
                    for k, mk in ARMS.items():
                        env = GridWorld(8, 0.2, slip, np.random.default_rng(1000 * s + maze))
                        ag = run_agent(env, mk(64, np.random.default_rng(s * 77 + maze)), budget)
                        env.rng = np.random.default_rng(99)
                        vals[k].append(evaluate(env, ag)[0])
                for k in ARMS:
                    r[f"slip{slip}_b{budget}_{k}"] = float(np.mean(vals[k]))
        res[s] = r; print("seed", s, flush=True)
    S = summarise(res)
    for slip in (0.0, 0.2):
        for b in (300, 1000, 3000):
            for o in ("q", "replay10", "dyna10_corrupt30"):
                S[f"DIFF_slip{slip}_b{b}_dyna10_minus_{o}"] = paired(res, f"slip{slip}_b{b}_dyna10", f"slip{slip}_b{b}_{o}")
    man = manifest("h8_imagination", "h8_gridworld_dyna", S, vars(a), t0,
                   ["Tabular gridworld; imagination = Dyna replay over a learned table model", "No hyperparameter tuning"])
    (ROOT / "evidence" / "h8_imagination_results.json").write_text(json.dumps({"manifest": man, "per_seed": res}, indent=1, default=float))
    for k, v in S.items():
        print(f"{k:42s} {v['mean']:.4f} ± {v['std']:.4f}" + (f"  ({v['n_positive']}/{v['n']} >0)" if "n_positive" in v else ""))


if __name__ == "__main__":
    main()
