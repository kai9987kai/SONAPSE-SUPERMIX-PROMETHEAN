"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/alignment.py); adapted for PROMETHEAN-full.
PLATOSPACE: closed-form orthogonal Procrustes alignment  Z_B ~ s (Z_A - mu_A) R + mu_B."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field
import numpy as np


@dataclass
class PCA:
    mean: np.ndarray
    components: np.ndarray  # (d, k)

    @classmethod
    def fit(cls, X, k):
        mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        return cls(mu, Vt[:k].T)

    def transform(self, X):
        return (X - self.mean) @ self.components

    def inverse(self, Z):
        return Z @ self.components.T + self.mean


@dataclass
class ProcrustesMap:
    """Donor->recipient map. Differing dims are handled by explicit PCA to a shared k
    (never zero-padding). `scale_mode`: 'lsq' -> s = tr(Sigma)/||X||_F^2;
    'norm_ratio' -> s = ||Y||_F/||X||_F (global norm matching); 'none' -> s=1."""
    pca_a: PCA
    pca_b: PCA
    R: np.ndarray
    s: float
    fit_hash: str
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, ZA, ZB, k=None, scale_mode="lsq", topology_signature=""):
        assert len(ZA) == len(ZB), "anchors must be paired"
        k = k or min(ZA.shape[1], ZB.shape[1], len(ZA) - 1)
        if k > min(ZA.shape[1], ZB.shape[1]):
            raise ValueError("k exceeds smaller representation dimension")
        pa, pb = PCA.fit(ZA, k), PCA.fit(ZB, k)
        X, Y = pa.transform(ZA), pb.transform(ZB)
        U, S, Vt = np.linalg.svd(X.T @ Y)
        R = U @ Vt
        if scale_mode == "lsq":
            s = float(S.sum() / (X ** 2).sum())
        elif scale_mode == "norm_ratio":
            s = float(np.linalg.norm(Y) / np.linalg.norm(X))
        else:
            s = 1.0
        h = hashlib.sha256(ZA.tobytes() + ZB.tobytes() + topology_signature.encode()).hexdigest()[:16]
        return cls(pa, pb, R, s, h, {"k": k, "scale_mode": scale_mode, "topology": topology_signature})

    @classmethod
    def fit_published(cls, ZA, ZB, topology_signature=""):
        """Plato's Key (Hazy Research, 2026-11-25) as described in the post: no PCA; full-width
        (semi-)orthogonal R from the thin SVD of the centred cross-covariance; global scale
        s = ||Z~_B||_F / ||Z~_A||_F (norm matching, the post's stated intent of matching the
        recipient's spread; the extracted equation's fraction orientation was ambiguous)."""
        assert len(ZA) == len(ZB), "anchors must be paired"
        dA, dB = ZA.shape[1], ZB.shape[1]
        ma, mb = ZA.mean(0), ZB.mean(0)
        X, Y = ZA - ma, ZB - mb
        U, S, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)   # (dA,r)(r)(r,dB), r=min(dA,dB)
        R = U @ Vt                                                # semi-orthogonal dA x dB
        s = float(np.linalg.norm(Y) / np.linalg.norm(X))
        ident = lambda d, m: PCA(m, np.eye(d))
        h = hashlib.sha256(ZA.tobytes() + ZB.tobytes() + topology_signature.encode()).hexdigest()[:16]
        return cls(ident(dA, ma), ident(dB, mb), R, s, h,
                   {"k": None, "scale_mode": "published_norm_ratio_fullwidth", "topology": topology_signature})

    def __call__(self, ZA):
        return self.pca_b.inverse(self.s * self.pca_a.transform(ZA) @ self.R)

    def is_valid_for(self, topology_signature):
        """Cache invalidation: a map is stale once either region's topology changes."""
        return self.meta.get("topology") == topology_signature


def random_orthogonal(k, rng):
    Q, Rr = np.linalg.qr(rng.standard_normal((k, k)))
    return Q * np.sign(np.diag(Rr))


def mutual_knn(ZA, ZB, k=10):
    """Mutual nearest-neighbour agreement (Huh et al. 2024 style kernel alignment metric)."""
    def knn(Z):
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        S = Z @ Z.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    a, b = knn(ZA), knn(ZB)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def cosine(a, b):
    return float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))


def procrustes_R(X, Y):
    U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
    return U @ Vt


class SharedSpace:
    """Generalised Procrustes analysis: one common k-dim space for >=2 models (anchors paired).
    Model i -> shared: PCA_k, centre, unit Frobenius scale, rotate by R_i. i -> j goes through it."""

    def __init__(self, Zs, k, iters=30, whiten=False):
        self.k, self.whiten = k, whiten
        self.pcas = [PCA.fit(Z, k) for Z in Zs]
        X = [p.transform(Z) for p, Z in zip(self.pcas, Zs)]
        self.wstd = [x.std(0) + 1e-9 if whiten else np.ones(k) for x in X]
        X = [x / w for x, w in zip(X, self.wstd)]
        self.norm = [np.linalg.norm(x) for x in X]
        X = [x / n for x, n in zip(X, self.norm)]
        self.R = [np.eye(k) for _ in X]
        M = X[0].copy()
        for _ in range(iters):
            self.R = [procrustes_R(x, M) for x in X]
            M = np.mean([x @ r for x, r in zip(X, self.R)], 0)
            M /= np.linalg.norm(M)
        self.residual = float(np.mean([np.linalg.norm(x @ r - M) for x, r in zip(X, self.R)]))

    def to_shared(self, i, Z):
        return (self.pcas[i].transform(Z) / self.wstd[i] / self.norm[i]) @ self.R[i]

    def from_shared(self, j, S):
        return self.pcas[j].inverse((S @ self.R[j].T) * self.norm[j] * self.wstd[j])

    def map(self, i, j, Z):
        return self.from_shared(j, self.to_shared(i, Z))


def rsa(ZA, ZB):
    """Representational similarity: Spearman correlation of the two cosine-distance RDMs."""
    def rdm(Z):
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        D = 1 - Z @ Z.T
        return D[np.triu_indices(len(Z), 1)]
    a, b = rdm(ZA), rdm(ZB)
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def serialize_map(m, path):
    """Versioned, pickle-free serialisation of a ProcrustesMap (npz + json meta)."""
    import json
    np.savez(path, pa_mean=m.pca_a.mean, pa_comp=m.pca_a.components, pb_mean=m.pca_b.mean,
             pb_comp=m.pca_b.components, R=m.R, s=np.array(m.s),
             meta=np.frombuffer(json.dumps({"format": "promethean-align-v1", "fit_hash": m.fit_hash, **m.meta}).encode(), np.uint8))


def load_map(path):
    import json
    z = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(z["meta"]).decode())
    if meta.get("format") != "promethean-align-v1":
        raise ValueError("unknown alignment format")
    fh = meta.pop("fit_hash"); meta.pop("format")
    return ProcrustesMap(PCA(z["pa_mean"], z["pa_comp"]), PCA(z["pb_mean"], z["pb_comp"]), z["R"], float(z["s"]), fh, meta)


class LstsqMap:
    """Unconstrained (ridge) linear adapter baseline fitted on the same anchors (ported from MVP h1_infogap)."""
    def __init__(self, ZA, ZB, lam=1e-2):
        self.ma, self.mb = ZA.mean(0), ZB.mean(0)
        X = ZA - self.ma
        self.W = np.linalg.solve(X.T @ X + lam * len(X) * np.eye(X.shape[1]), X.T @ (ZB - self.mb))

    def __call__(self, Z):
        return (Z - self.ma) @ self.W + self.mb
