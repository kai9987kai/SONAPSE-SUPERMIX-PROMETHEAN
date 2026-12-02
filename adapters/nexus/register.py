"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file adapters/nexus/register.py); adapted for PROMETHEAN-full.
Thin adapter over the existing nexus_research store (local SQLite upsert only; never syncs/uploads)."""
from __future__ import annotations
import json
from pathlib import Path

DEFAULT_CFG = Path(r"C:\Users\kai99\Desktop\kjk\nexus.yaml")


def register(evidence_json: Path, cfg_path: Path = DEFAULT_CFG):
    from nexus_research.config import NexusConfig
    from nexus_research.storage import NexusStore
    from nexus_research.schemas import ExperimentManifest
    m = json.loads(Path(evidence_json).read_text())["manifest"]
    m.setdefault("computational_budget", {})["wall_clock_seconds"] = m.pop("wall_clock_seconds", None)
    exp = ExperimentManifest(**m)
    store = NexusStore(NexusConfig.load(cfg_path))
    dup = store.find_duplicate_experiment(exp)
    if dup:
        return {"status": "duplicate", "id": str(dup)}
    store.upsert_experiment(exp)
    got = store.get_experiment(exp.experiment_id)
    return {"status": "registered", "id": got.experiment_id, "integrity": got.integrity_hash[:16]}
