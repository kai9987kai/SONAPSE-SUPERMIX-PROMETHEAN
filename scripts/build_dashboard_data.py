"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file scripts/build_dashboard_data.py); adapted for PROMETHEAN-full.
Builds dashboard/data.json from REAL artifacts (engine side; the UI never trains anything).

Contents (every block carries a provenance string; all are measured or computed from real artifacts):
  experiments : every evidence/*.json manifest (id, protocol, key means, CIs, paired DIFFs)
  connectome  : a PROMETHEAN Connectome (L-view region, donor region, graft, head) built from the
                MVP-style regions; per-region mean activation on 200 test images (measured)
  alignment   : 2-D PCA of recipient states vs Procrustes-mapped donor states (measured, test split)
  curves      : Dust vs backprop validation accuracy every 20 steps for 600 steps (measured)
  causal_lab  : float weights of a Dust-trained 64-32-10 student + donor-graft map + 300 test images,
                so the browser can ablate units / inject states and recompute accuracy exactly
  commands    : CLI commands for training modes / export / replay (the UI shows them; it cannot run them)
"""
import json, sys, glob
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from promethean.evaluation.data import data, acc, KNOWN
from promethean.core.nn import MLP, xent
from promethean.core import backprop
from promethean.dust.reference import DustTrainer
from promethean.alignment.procrustes import ProcrustesMap
from promethean.connectome.graph import Connectome, Region
from promethean.runtime.utils import atomic_write_json

D = data(); Xtr, ytr, Xva, yva, Xte, yte, Xan = (D[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte", "Xan"))
out = {"schema": "promethean-dashboard-v1"}

exps = []
for f in sorted(glob.glob(str(ROOT / "evidence" / "*.json"))):
    j = json.loads(Path(f).read_text()); m = j.get("manifest", {})
    st = m.get("statistical_results", {})
    exps.append({"file": Path(f).name, "id": m.get("experiment_id"), "protocol": m.get("protocol"),
                 "limitations": m.get("known_limitations", []),
                 "metrics": {k: v for k, v in st.items() if not k.startswith("DIFF_")},
                 "diffs": {k: v for k, v in st.items() if k.startswith("DIFF_")}})
out["experiments"] = {"provenance": "measured", "items": exps}

rng = np.random.default_rng(0)
A = backprop.train(MLP([64, 64, 10], np.random.default_rng(1000)), Xtr, ytr, epochs=40, rng=np.random.default_rng(0))
kb = ytr < KNOWN
B = backprop.train(MLP([64, 48, 10], np.random.default_rng(2000)), Xtr[kb], ytr[kb], epochs=40, rng=np.random.default_rng(1))
mp = ProcrustesMap.fit_published(B.hidden(Xan), A.hidden(Xan))
Z = np.vstack([A.hidden(Xte), mp(B.hidden(Xte))]); Zc = Z - Z.mean(0)
U, S, Vt = np.linalg.svd(Zc, full_matrices=False); P = Zc @ Vt[:2].T
out["alignment"] = {"provenance": "measured", "note": "PCA-2 of donor A test states (circles) vs recipient B states mapped into A space (crosses)",
                    "points": [{"x": float(p[0]), "y": float(p[1]), "cls": int(c), "src": s}
                               for p, c, s in zip(P, np.r_[yte, yte], ["A"] * len(yte) + ["B->A"] * len(yte))]}

c = Connectome()
c.add_region(Region("image_in", 64, "input", "linear")); c.add_region(Region("donor_A", 64, "dense", "relu", frozen=True))
c.add_region(Region("recipient_B", 48, "dense", "relu", frozen=True)); c.add_region(Region("graft", 64, "graft", "linear"))
c.add_region(Region("head", 10, "readout", "linear", plasticity="dust"))
c.connect("image_in", "donor_A", rng); c.connect("image_in", "recipient_B", rng)
c.connect("recipient_B", "graft", rng); c.connect("donor_A", "head", rng); c.connect("graft", "head", rng, delay=1)
c.edges[0].W = A.layers[0][0].copy(); c.regions["donor_A"].bias = A.layers[0][1].copy()
c.edges[1].W = B.layers[0][0].copy(); c.regions["recipient_B"].bias = B.layers[0][1].copy()
c.edges[2].W = (mp.s * mp.R).copy(); c.regions["graft"].bias = (mp.pca_b.mean - mp.s * mp.pca_a.mean @ mp.R)
st = c.run({"image_in": Xte[:200]}, 3)
# Layout computed from the graph itself: x = longest-path depth from the input region (edges with a
# delay are feedback and excluded from depth), y = evenly spaced within a depth level, ordered by size.
_depth = {n: 0 for n in c.regions}
for _ in range(len(c.regions)):
    for e in c.edges:
        if not e.delay:
            _depth[e.dst] = max(_depth[e.dst], _depth[e.src] + 1)
_levels = {}
for n in c.regions:
    _levels.setdefault(_depth[n], []).append(n)
_maxd = max(_levels)
layout = {}
for d, names in _levels.items():
    names = sorted(names, key=lambda n: -c.regions[n].size)
    for i, n in enumerate(names):
        layout[n] = [80 + 720 * d / max(1, _maxd), 180 if len(names) == 1 else 70 + 220 * i / (len(names) - 1)]
out["connectome"] = {"provenance": "measured (activations); layout computed from graph topology (longest-path depth)",
                     "layout": layout, "depth": _depth,
                     "regions": [{**c.contract(n), "mean_activation": float(np.abs(st[n]).mean())} for n in c.regions],
                     "edges": [{"src": e.src, "dst": e.dst, "delay": e.delay, "sign": e.sign, "n": int(e.W.size),
                                "mean_abs_w": float(np.abs(e.W).mean())} for e in c.edges], "log": c.log}

curves = {"step": [], "dust_val": [], "bp_val": []}
md = MLP([64, 32, 10], np.random.default_rng(5)); tr = DustTrainer(md, lambda o, c: xent(o, c, reduce=False), lr=0.05, rng=np.random.default_rng(6))
mb = MLP([64, 32, 10], np.random.default_rng(5)); r = np.random.default_rng(7)
for s in range(601):
    j = r.integers(0, len(Xtr), 64)
    if s % 20 == 0:
        curves["step"].append(s); curves["dust_val"].append(acc(md.forward(Xva), yva)); curves["bp_val"].append(acc(mb.forward(Xva), yva))
    tr.step(Xtr[j], ytr[j])
    for i, (gW, gb) in enumerate(backprop.grads(mb, Xtr[j], ytr[j])):
        mb.layers[i][0] -= 0.1 * gW; mb.layers[i][1] -= 0.1 * gb
out["curves"] = {"provenance": "measured", "note": "validation accuracy, 64-32-10, same sample stream; Dust lr .05, BP SGD lr .1", **curves,
                 "dust_forward_evals_per_step": 33, "bp_forward_backward_per_step": "1+1"}

idx = np.random.default_rng(3).choice(len(Xte), 300, replace=False)
out["causal_lab"] = {"provenance": "measured live in the browser on these exact weights",
                     "W1": md.layers[0][0].round(5).tolist(), "b1": md.layers[0][1].round(5).tolist(),
                     "W2": md.layers[1][0].round(5).tolist(), "b2": md.layers[1][1].round(5).tolist(),
                     "X": Xte[idx].round(4).tolist(), "y": yte[idx].tolist()}
out["commands"] = {
    "install": "pip install -e .[test]",
    "tests": "python -m pytest -q",
    "train_backprop_baseline / dust / nodepert": "python experiments/mvp.py --seeds 5 [--optimizer dust|nodepert]",
    "local_plasticity / hybrid / full (A-J)": "python experiments/abj_table.py --seeds 5",
    "pipeline (resumable, stages 0-10)": "python scripts/pipeline.py --stages 0-10",
    "export compact model": "python experiments/h9_multiteacher.py --seeds 8   # exports int8/int4/low-rank variants",
    "replay an experiment": "python scripts/pipeline.py --stages <n> --force",
    "dashboard": "python scripts/build_dashboard_data.py && python -m http.server 8765 -d dashboard"}
print("dashboard data sha:", atomic_write_json(ROOT / "dashboard" / "data.json", out)[:16])
