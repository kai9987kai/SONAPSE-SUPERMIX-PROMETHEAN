"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/export.py); adapted for PROMETHEAN-full.
Int8 export (symmetric per-output-column) and standalone NumPy inference."""
from __future__ import annotations
import hashlib, io, json, zipfile
import numpy as np


def export_int8(model, path, meta=None):
    arrays = {}
    for i, (W, b) in enumerate(model.layers):
        s = np.abs(W).max(0) / 127 + 1e-12
        arrays[f"W{i}"] = np.clip(np.round(W / s), -127, 127).astype(np.int8)
        arrays[f"s{i}"] = s.astype(np.float16)
        arrays[f"b{i}"] = b.astype(np.float16)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays, meta=np.frombuffer(json.dumps(meta or {}).encode(), np.uint8))
    data = buf.getvalue()
    with open(path, "wb") as f:
        f.write(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "weight_bytes": int(sum(a.nbytes for a in arrays.values()))}


def load_int8(path):
    z = np.load(path, allow_pickle=False)  # safe: no pickled objects
    n = len([k for k in z.files if k.startswith("W")])
    return [(z[f"W{i}"].astype(np.float32) * z[f"s{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(n)]


def infer(layers, x):
    h = x
    for i, (W, b) in enumerate(layers):
        h = h @ W + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h


def _pack4(q):
    """int4 in [-7,7] -> uint8 nibbles (two per byte)."""
    u = (q.astype(np.int16) + 8).astype(np.uint8).ravel()
    if len(u) % 2:
        u = np.append(u, 8)
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8)


def _unpack4(p, n):
    u = np.empty(len(p) * 2, np.uint8); u[0::2] = p & 15; u[1::2] = p >> 4
    return u[:n].astype(np.int16) - 8


def export_compact(model, path, bits=8, rank=None, meta=None):
    """Export with int8/int4 per-column symmetric quantisation and optional low-rank factorisation
    of every weight matrix (W ~ A @ B, rank r). Returns a size breakdown (bytes)."""
    arrays, shapes = {}, {}
    qmax = 127 if bits == 8 else 7
    def q(name, W):
        s = np.abs(W).max(0) / qmax + 1e-12
        qi = np.clip(np.round(W / s), -qmax, qmax)
        arrays[f"{name}_q"] = qi.astype(np.int8) if bits == 8 else _pack4(qi)
        arrays[f"{name}_s"] = s.astype(np.float16); shapes[name] = list(W.shape)
    for i, (W, b) in enumerate(model.layers):
        if rank and min(W.shape) > rank:
            U, S, Vt = np.linalg.svd(W, full_matrices=False)
            q(f"A{i}", U[:, :rank] * S[:rank]); q(f"B{i}", Vt[:rank])
        else:
            q(f"W{i}", W)
        arrays[f"b{i}"] = b.astype(np.float16)
    topo = {"format": "promethean-compact-v1", "bits": bits, "rank": rank, "n_layers": len(model.layers),
            "shapes": shapes, "act": "relu", **(meta or {})}
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays, meta=np.frombuffer(json.dumps(topo).encode(), np.uint8))
    data = buf.getvalue()
    with open(path, "wb") as f:
        f.write(data)
    wb = sum(v.nbytes for k, v in arrays.items() if k.endswith("_q"))
    qb = sum(v.nbytes for k, v in arrays.items() if k.endswith("_s"))
    bb = sum(v.nbytes for k, v in arrays.items() if k.startswith("b"))
    return {"total_file_bytes": len(data), "weight_bytes_raw": int(wb), "quant_meta_bytes_raw": int(qb),
            "bias_bytes_raw": int(bb), "topology_json_bytes": len(json.dumps(topo)), "tokenizer_bytes": 0,
            "alignment_bytes": 0, "persistent_memory_bytes": 0,
            "runtime_dependency": "numpy only (promethean.export.infer_compact)",
            "sha256": hashlib.sha256(data).hexdigest()}


def load_compact(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(z["meta"]).decode())
    if meta.get("format") != "promethean-compact-v1":
        raise ValueError("unknown compact format")
    def dq(name):
        shp = meta["shapes"][name]; s = z[f"{name}_s"].astype(np.float32)
        qi = z[f"{name}_q"].astype(np.float32) if meta["bits"] == 8 else _unpack4(z[f"{name}_q"], shp[0] * shp[1]).astype(np.float32)
        return qi.reshape(shp) * s
    layers = []
    for i in range(meta["n_layers"]):
        W = dq(f"W{i}") if f"W{i}" in meta["shapes"] else dq(f"A{i}") @ dq(f"B{i}")
        layers.append((W, z[f"b{i}"].astype(np.float32)))
    return layers
