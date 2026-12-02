"""Read-only adapter: SONAPSE checkpoints in the NEXUS content-addressed store -> NumPy arrays.

Formats found in <NEXUS>/data/checkpoints/sonapse (inspected 2026-12-02):
  *_connectome_latest.npz        dense recurrent weights (48x48 float32) + dendrite_state + step
  *_structural_weights_seed*.npz scipy-CSR sparse matrix (indices/indptr/data/shape/format)
  *.scx                          HDF5 (attrs scx.format / scx.spec_version); weight datasets e.g.
                                 extensions/sonapse.oneiris/model/cells.*.weight_hh, communication/*/weights
Safety: .npz loaded with allow_pickle=False (object arrays are refused, e.g. omni_latest.npz);
HDF5 is read as data only via h5py; nothing in the store is ever written; sha256 recorded.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np

DEFAULT_DIR = Path(r"C:\Users\kai99\Desktop\kjk\data\checkpoints\sonapse")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def discover(directory: Path = DEFAULT_DIR):
    """Inventory of every checkpoint with format, loadability and weight-matrix shapes."""
    out = []
    for p in sorted(Path(directory).rglob("*")):
        if p.suffix not in (".npz", ".scx"):
            continue
        rec = {"path": str(p), "name": p.name, "bytes": p.stat().st_size, "sha256": _sha(p)}
        try:
            if p.suffix == ".npz":
                z = np.load(p, allow_pickle=False)
                rec["arrays"] = {k: list(z[k].shape) for k in z.files}
                rec["kind"] = ("dense_connectome" if "weights" in z.files else
                               "csr_sparse" if "indptr" in z.files else "other_npz")
            else:
                rec["arrays"] = {k: list(v.shape) for k, v in scx_arrays(p).items()}
                rec["kind"] = "scx_hdf5"
            rec["loadable"] = True
        except Exception as e:
            rec["loadable"], rec["error"] = False, f"{type(e).__name__}: {e}"[:200]
        out.append(rec)
    return out


def load_connectome_npz(path):
    z = np.load(path, allow_pickle=False)
    W = z["weights"].astype(np.float64)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("expected a square recurrent weight matrix")
    return {"W": W, "dendrite_state": z["dendrite_state"].astype(np.float64) if "dendrite_state" in z.files else None,
            "step": int(z["step"][0]) if "step" in z.files else None, "sha256": _sha(path)}


def load_csr_npz(path):
    z = np.load(path, allow_pickle=False)
    if bytes(z["format"]).decode() not in ("csr", "b'csr'"):
        raise ValueError("not a CSR matrix")
    n, m = (int(v) for v in z["shape"])
    W = np.zeros((n, m))
    indptr, indices, data = z["indptr"], z["indices"], z["data"]
    for r in range(n):
        W[r, indices[indptr[r]:indptr[r + 1]]] = data[indptr[r]:indptr[r + 1]]
    return {"W": W, "nnz": int(len(data)), "sha256": _sha(path)}


def scx_arrays(path, min_ndim=2):
    """All numeric datasets of an SCX (HDF5) file with ndim >= min_ndim, keyed by HDF5 path."""
    import h5py
    out = {}
    with h5py.File(path, "r") as h:
        if "scx.format" not in h.attrs:
            raise ValueError("not an SCX file (missing scx.format attribute)")
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu" and obj.ndim >= min_ndim and obj.size > 0:
                out[name] = obj[()].astype(np.float64)
        h.visititems(visit)
    return out
