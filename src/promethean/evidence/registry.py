"""Evidence summaries and NEXUS manifests for PROMETHEAN-full. Ported from the frozen MVP
(experiments/h5_platos_key.py summarise/paired/manifest, adapters/nexus/register.py); adapted:
project_id is `PROMETHEAN-full`, experiment ids are prefixed `promfull_`.

Registration is LOCAL ONLY (NexusStore.upsert_experiment on the existing SQLite store). Nothing here
syncs or uploads.
"""
from __future__ import annotations
import hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np

PROJECT_ID = "PROMETHEAN-full"
REPO = "local:PROMETHEAN-Antigravity-Prompt"
DEFAULT_CFG = Path(r"C:\Users\kai99\Desktop\kjk\nexus.yaml")


def summarise(res):
    S = {}
    for k in res[next(iter(res))]:
        v = np.array([res[s][k] for s in res], float); n = len(v)
        sd = float(v.std(ddof=1)) if n > 1 else 0.0
        S[k] = {"mean": float(v.mean()), "std": sd, "ci95_halfwidth": float(1.96 * sd / np.sqrt(n)) if n > 1 else None, "n": n}
    return S


def paired(res, a, b):
    d = np.array([res[s][a] - res[s][b] for s in res]); n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    return {"mean": float(d.mean()), "std": sd, "ci95_halfwidth": float(1.96 * sd / np.sqrt(n)) if n > 1 else None,
            "n": n, "n_positive": int((d > 0).sum())}


def manifest(name, protocol, S, args, t0, lim, tier="pilot"):
    return {"experiment_id": f"promfull_{name}_{hashlib.sha256(json.dumps(S, sort_keys=True).encode()).hexdigest()[:12]}",
            "project_id": PROJECT_ID, "programme": "shared", "repository_url": REPO,
            "protocol": protocol, "architecture_identity": "promethean_full_numpy", "dataset_identity": "sklearn.load_digits",
            "training_config": args, "random_seed": None, "runtime_tier": tier,
            "hardware_info": {"platform": platform.platform(), "python": sys.version.split()[0]},
            "dependency_versions": {"numpy": np.__version__}, "status": "completed",
            "evaluation_metrics": {k: v["mean"] for k, v in S.items()}, "statistical_results": S,
            "wall_clock_seconds": time.time() - t0, "known_limitations": lim, "evidence_quality": "reproducible_experiment"}


def register(evidence_json, cfg_path=DEFAULT_CFG):
    from nexus_research.config import NexusConfig
    from nexus_research.storage import NexusStore
    from nexus_research.schemas import ExperimentManifest
    m = json.loads(Path(evidence_json).read_text())["manifest"]
    if m.get("project_id") != PROJECT_ID:
        raise ValueError("refusing to register a non-PROMETHEAN-full manifest")
    m.setdefault("computational_budget", {})["wall_clock_seconds"] = m.pop("wall_clock_seconds", None)
    exp = ExperimentManifest(**m)
    store = NexusStore(NexusConfig.load(cfg_path))
    dup = store.find_duplicate_experiment(exp)
    if dup:
        return {"status": "duplicate", "id": str(dup)}
    store.upsert_experiment(exp)
    got = store.get_experiment(exp.experiment_id)
    return {"status": "registered", "id": got.experiment_id, "integrity": got.integrity_hash[:16]}
