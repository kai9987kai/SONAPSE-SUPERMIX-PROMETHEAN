"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/runtime.py); adapted for PROMETHEAN-full.
Runtime utilities: config validation, deterministic seeding, structured JSONL logging, atomic
writes, explicit budgets, hardware detection, leakage checks. Pure stdlib + numpy."""
from __future__ import annotations
import hashlib, json, os, platform, shutil, tempfile, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np


def atomic_write_bytes(path, data: bytes):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    with os.fdopen(fd, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path, obj):
    return atomic_write_bytes(path, json.dumps(obj, indent=1, default=float).encode())


class JsonlLogger:
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event, **kw):
        rec = {"t": time.time(), "event": event, **kw}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        return rec


@dataclass
class Budget:
    max_seconds: float = 3600.0
    max_forward_evals: int = 10**9
    min_free_disk_gb: float = 15.0
    started: float = field(default_factory=time.time)

    def check(self, forward_evals=0, path="."):
        if time.time() - self.started > self.max_seconds:
            raise TimeoutError("wall-clock budget exhausted")
        if forward_evals > self.max_forward_evals:
            raise RuntimeError("forward-evaluation budget exhausted")
        free = shutil.disk_usage(path).free / 1e9
        if free < self.min_free_disk_gb:
            raise RuntimeError(f"disk floor: {free:.1f} GB free < {self.min_free_disk_gb} GB")


@dataclass
class ExperimentConfig:
    name: str
    script: str
    seeds: int = 5
    args: dict = field(default_factory=dict)
    forward_only: bool = True
    max_seconds: float = 3600.0
    stage: int = 0

    def __post_init__(self):
        if not self.name.replace("_", "").isalnum():
            raise ValueError("config name must be alphanumeric/underscore")
        if not (1 <= self.seeds <= 64):
            raise ValueError("seeds must be in [1, 64]")
        if not (0 <= self.stage <= 10):
            raise ValueError("stage must be 0..10")
        if not str(self.script).endswith(".py"):
            raise ValueError("script must be a .py file")


def hardware():
    info = {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "numpy": np.__version__}
    try:
        import torch
        info["torch"] = torch.__version__; info["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        info["torch"] = None; info["cuda"] = False
    return info


def seed_all(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    return np.random.default_rng(seed)


def assert_no_leakage(*index_sets):
    """Raise if any two id sets (train / val / test / anchors) overlap."""
    sets = [set(map(int, s)) for s in index_sets]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i] & sets[j]:
                raise AssertionError(f"leakage between split {i} and {j}: {len(sets[i] & sets[j])} ids")
    return True


def rows_hash(X):
    return hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()


def assert_disjoint_rows(*arrays):
    hs = [set(map(rows_hash, A)) for A in arrays]
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            if hs[i] & hs[j]:
                raise AssertionError(f"identical rows shared between split {i} and {j}: {len(hs[i] & hs[j])}")
    return True
