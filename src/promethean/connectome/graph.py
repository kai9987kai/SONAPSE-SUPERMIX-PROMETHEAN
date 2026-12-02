"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/connectome.py); adapted for PROMETHEAN-full.
MORPHOCORE: a typed, directed region graph executed with batched tensor ops (no per-neuron objects).

Region: a vector population with a contract (size, kind, activation, frozen, plasticity policy).
Edge  : dense or masked-sparse weight matrix between regions, sign (+1 excitatory, -1 inhibitory,
        0 = mixed/learned), integer delay in steps (delays use a ring buffer of past activations).
Execution: for T steps, every region's input = sum over incoming edges of sign*|W|-or-W applied to
the source state `delay` steps ago, plus external input; regions are updated synchronously.
Structural mutations happen only between steps through methods that validate invariants and keep a
snapshot for rollback. Serialization is npz + json (no pickle).
"""
from __future__ import annotations
import copy, json
from dataclasses import dataclass, field
import numpy as np

ACTS = {"relu": lambda z: np.maximum(z, 0), "tanh": np.tanh, "linear": lambda z: z,
        "step": lambda z: (z > 0).astype(float)}
KINDS = {"input", "dense", "recurrent", "graft", "memory", "readout", "modulator"}


@dataclass
class Region:
    name: str
    size: int
    kind: str = "dense"
    act: str = "relu"
    frozen: bool = False
    plasticity: str = "none"   # none | dust | hebb | oja | eligibility
    bias: np.ndarray = None

    def __post_init__(self):
        if self.kind not in KINDS or self.act not in ACTS:
            raise ValueError(f"bad region {self.name}")
        if self.bias is None:
            self.bias = np.zeros(self.size)


@dataclass
class Edge:
    src: str
    dst: str
    W: np.ndarray
    sign: int = 0
    delay: int = 0
    mask: np.ndarray = None

    def effective(self):
        W = self.W if self.mask is None else self.W * self.mask
        return W if self.sign == 0 else self.sign * np.abs(W)


@dataclass
class Connectome:
    regions: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    _snap: list = field(default_factory=list, repr=False)
    log: list = field(default_factory=list, repr=False)

    # ---- construction / contracts ----
    def add_region(self, r: Region):
        self._mutating("add_region", r.name)
        if r.name in self.regions:
            raise ValueError("duplicate region")
        self.regions[r.name] = r; self.validate()

    def connect(self, src, dst, rng, scale=None, sign=0, delay=0, density=1.0):
        self._mutating("connect", f"{src}->{dst}")
        a, b = self.regions[src].size, self.regions[dst].size
        W = rng.standard_normal((a, b)) * (scale or np.sqrt(2 / a))
        mask = None if density >= 1 else (rng.random((a, b)) < density).astype(float)
        self.edges.append(Edge(src, dst, W, sign, delay, mask)); self.validate()

    def contract(self, name):
        r = self.regions[name]
        ins = [e for e in self.edges if e.dst == name]; outs = [e for e in self.edges if e.src == name]
        return {"name": name, "kind": r.kind, "size": r.size, "act": r.act, "frozen": r.frozen,
                "plasticity": r.plasticity, "in": [(e.src, e.W.shape, e.delay, e.sign) for e in ins],
                "out": [(e.dst, e.W.shape, e.delay, e.sign) for e in outs],
                "params": int(sum(e.W.size for e in ins) + r.size)}

    def n_params(self):
        return int(sum(e.W.size if e.mask is None else e.mask.sum() for e in self.edges) + sum(r.size for r in self.regions.values()))

    def validate(self):
        for e in self.edges:
            if e.src not in self.regions or e.dst not in self.regions:
                raise ValueError("dangling edge")
            if e.W.shape != (self.regions[e.src].size, self.regions[e.dst].size):
                raise ValueError(f"shape mismatch on {e.src}->{e.dst}")
            if e.delay < 0 or e.sign not in (-1, 0, 1):
                raise ValueError("bad delay/sign")
            if not np.isfinite(e.W).all():
                raise ValueError("non-finite weights")
        for r in self.regions.values():
            if r.bias.shape != (r.size,):
                raise ValueError("bias shape")
        return True

    # ---- execution ----
    def run(self, inputs: dict, steps: int, clip=10.0):
        """inputs: region -> (B, size) external drive (held constant). Returns final states."""
        B = len(next(iter(inputs.values())))
        maxd = max([e.delay for e in self.edges] + [0])
        hist = [{n: np.zeros((B, r.size)) for n, r in self.regions.items()} for _ in range(maxd + 1)]
        for _ in range(steps):
            cur = hist[-1]; new = {}
            for n, r in self.regions.items():
                z = np.zeros((B, r.size)) + r.bias
                if n in inputs:
                    z = z + inputs[n]
                for e in self.edges:
                    if e.dst == n:
                        z = z + hist[-1 - e.delay][e.src] @ e.effective()
                new[n] = np.clip(ACTS[r.act](z), -clip, clip) if r.kind != "input" else (inputs.get(n, z))
            hist = hist[1:] + [new]
        return hist[-1]

    # ---- structural plasticity with rollback ----
    def _mutating(self, op, what):
        self._snap.append((copy.deepcopy(self.regions), copy.deepcopy(self.edges)))
        self._snap = self._snap[-20:]
        self.log.append({"op": op, "target": what})

    def rollback(self):
        if not self._snap:
            raise RuntimeError("nothing to roll back")
        self.regions, self.edges = self._snap.pop()
        self.log.append({"op": "rollback"})

    def grow(self, name, n_new, rng, scale=0.01):
        """Neurogenesis: append n_new units; new outgoing weights ~0 (approx. function-preserving)."""
        self._mutating("grow", name)
        r = self.regions[name]
        if r.frozen:
            raise ValueError("cannot grow a frozen region")
        r.size += n_new; r.bias = np.concatenate([r.bias, np.zeros(n_new)])
        for e in self.edges:
            if e.dst == name:
                e.W = np.hstack([e.W, rng.standard_normal((e.W.shape[0], n_new)) * np.sqrt(2 / e.W.shape[0])])
                if e.mask is not None:
                    e.mask = np.hstack([e.mask, np.ones((e.mask.shape[0], n_new))])
            if e.src == name:
                e.W = np.vstack([e.W, rng.standard_normal((n_new, e.W.shape[1])) * scale])
                if e.mask is not None:
                    e.mask = np.vstack([e.mask, np.ones((n_new, e.mask.shape[1]))])
        self.validate()

    def prune_units(self, name, keep):
        self._mutating("prune", name)
        keep = np.sort(np.asarray(keep)); r = self.regions[name]
        r.size = len(keep); r.bias = r.bias[keep]
        for e in self.edges:
            if e.dst == name:
                e.W = e.W[:, keep]; e.mask = None if e.mask is None else e.mask[:, keep]
            if e.src == name:
                e.W = e.W[keep]; e.mask = None if e.mask is None else e.mask[keep]
        self.validate()

    def prune_synapses(self, frac):
        """Global magnitude pruning of non-frozen edges via masks."""
        self._mutating("prune_synapses", frac)
        for e in self.edges:
            if self.regions[e.dst].frozen:
                continue
            m = np.ones_like(e.W) if e.mask is None else e.mask
            w = np.abs(e.W) * m; thr = np.quantile(w[m > 0], frac) if (m > 0).any() else 0
            e.mask = (w > thr).astype(float)
        self.validate()

    # ---- serialization (no pickle) ----
    def save(self, path):
        arrs, meta = {}, {"format": "promethean-connectome-v1", "regions": [], "edges": []}
        for n, r in self.regions.items():
            meta["regions"].append({k: getattr(r, k) for k in ("name", "size", "kind", "act", "frozen", "plasticity")})
            arrs[f"b__{n}"] = r.bias
        for i, e in enumerate(self.edges):
            meta["edges"].append({"src": e.src, "dst": e.dst, "sign": e.sign, "delay": e.delay, "masked": e.mask is not None})
            arrs[f"W__{i}"] = e.W
            if e.mask is not None:
                arrs[f"M__{i}"] = e.mask
        np.savez_compressed(path, **arrs, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(bytes(z["meta"]).decode())
        if meta.get("format") != "promethean-connectome-v1":
            raise ValueError("unknown connectome format")
        c = cls()
        for r in meta["regions"]:
            c.regions[r["name"]] = Region(**r, bias=z[f"b__{r['name']}"])
        for i, e in enumerate(meta["edges"]):
            c.edges.append(Edge(e["src"], e["dst"], z[f"W__{i}"], e["sign"], e["delay"], z[f"M__{i}"] if e["masked"] else None))
        c.validate()
        return c
