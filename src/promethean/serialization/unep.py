"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/unep.py); adapted for PROMETHEAN-full.
Universal Neural Exchange Protocol (UNEP) — optional §16 prototype.

A packet carries internal representations plus the metadata a receiver needs to decide whether it
can consume them: representation dim, modality, source model + layer, position/temporal context,
normalisation statistics, representation version, alignment id, confidence and compute cost.
Receivers declare a contract; `check` explains incompatibilities; `convert` applies registered
closed-form bridges (e.g. PLATOSPACE maps), chaining them through a registry when no direct bridge
exists. Universal compatibility is NOT assumed: an unregistered pair is refused, never padded.
SONAPSE-SCX (@2c836e2, MIT; README and module list inspected, code not reviewed line by line) is an
HDF5 whole-connectome checkpoint/exchange format (SCX 1.0) with experimental "transplant packages".
UNEP is a lighter per-representation packet layer; a PROMETHEAN->SCX exporter is future work.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field, asdict
from collections import deque
import numpy as np

VERSION = "unep-0.1"


@dataclass
class Packet:
    states: np.ndarray
    source_model: str
    layer: str
    modality: str
    position: str = "pooled"
    mean: list | None = None
    std: list | None = None
    alignment_id: str | None = None
    confidence: float = 1.0
    flops_per_item: int = 0
    version: str = VERSION

    @property
    def dim(self):
        return int(self.states.shape[1])

    def meta(self):
        d = {k: v for k, v in asdict(self).items() if k != "states"}
        d["dim"] = self.dim; d["n"] = int(self.states.shape[0])
        d["sha256"] = hashlib.sha256(np.ascontiguousarray(self.states).tobytes()).hexdigest()
        return d

    def save(self, path):
        np.savez_compressed(path, states=self.states, meta=np.frombuffer(json.dumps(self.meta()).encode(), np.uint8))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False); m = json.loads(bytes(z["meta"]).decode())
        if m.get("version") != VERSION:
            raise ValueError("unsupported UNEP version")
        st = z["states"]
        if hashlib.sha256(np.ascontiguousarray(st).tobytes()).hexdigest() != m["sha256"]:
            raise ValueError("integrity check failed")
        for k in ("dim", "n", "sha256"):
            m.pop(k)
        return cls(states=st, **m)


@dataclass
class Contract:
    model: str
    layer: str
    dim: int
    modalities: tuple = ("any",)
    min_confidence: float = 0.0


def check(p: Packet, c: Contract):
    problems = []
    if p.version != VERSION: problems.append("version")
    if p.dim != c.dim: problems.append(f"dim {p.dim} != {c.dim} (needs a registered bridge)")
    if "any" not in c.modalities and p.modality not in c.modalities: problems.append(f"modality {p.modality}")
    if p.confidence < c.min_confidence: problems.append("confidence below contract")
    if not np.isfinite(p.states).all(): problems.append("non-finite states")
    return problems


@dataclass
class BridgeRegistry:
    bridges: dict = field(default_factory=dict)   # (src_model, src_layer) -> {(dst_model, dst_layer): (fn, align_id)}

    def register(self, src, dst, fn, align_id):
        self.bridges.setdefault(src, {})[dst] = (fn, align_id)

    def route(self, src, dst):
        q, prev = deque([src]), {src: None}
        while q:
            n = q.popleft()
            if n == dst:
                path = []
                while prev[n] is not None:
                    path.append((prev[n], n)); n = prev[n]
                return path[::-1]
            for m in self.bridges.get(n, {}):
                if m not in prev:
                    prev[m] = n; q.append(m)
        return None

    def convert(self, p: Packet, c: Contract):
        path = self.route((p.source_model, p.layer), (c.model, c.layer))
        if path is None:
            raise LookupError("no registered bridge; refusing to pad or guess")
        Z, ids = p.states, []
        for a, b in path:
            fn, aid = self.bridges[a][b]; Z = fn(Z); ids.append(aid)
        out = Packet(Z, c.model, c.layer, p.modality, p.position, alignment_id="+".join(ids),
                     confidence=p.confidence * (0.99 ** (len(path) - 1)), flops_per_item=p.flops_per_item)
        probs = check(out, c)
        if probs:
            raise ValueError(f"converted packet violates contract: {probs}")
        return out
