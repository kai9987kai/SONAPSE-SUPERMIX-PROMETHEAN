"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/recursion.py); adapted for PROMETHEAN-full.
RECURSIONCORE: bounded recurrent region with adaptive halting, trainable by BPTT (baseline) or by
sequence-level Dust (activation perturbation at every unrolled step; experimental extension —
the Dust paper does not validate recurrent credit assignment).

Cell:  z_t = h_{t-1} W + x_t U + b ;  h_t = clip(tanh(z_t), +-1)    readout  y = h_T V + c
After the input sequence the cell may "ponder": extra steps with zero input until
||h_{k+1} - h_k||_inf < tol or max_ponder reached (adaptive halting; depth is reported).
"""
from __future__ import annotations
import numpy as np


class RecurrentRegion:
    def __init__(self, din, dh, dout, rng, max_ponder=0, tol=1e-3):
        s = 1 / np.sqrt(dh)
        self.W = rng.standard_normal((dh, dh)) * s * 0.5
        self.U = rng.standard_normal((din, dh)) * 0.5
        self.b = np.zeros(dh)
        self.V = rng.standard_normal((dh, dout)) * s
        self.c = np.zeros(dout)
        self.max_ponder, self.tol = max_ponder, tol
        self.last_depth = 0

    def params(self):
        return [self.W, self.U, self.b, self.V, self.c]

    def unroll(self, X, noise=None):
        """X: (B, T, din). noise: dict t -> (B, dh) added to z_t. Returns y, hs, zs."""
        B, T, _ = X.shape
        h = np.zeros((B, self.W.shape[0])); hs, zs = [h], []
        steps = T + self.max_ponder
        depth = T
        for t in range(steps):
            x = X[:, t] if t < T else np.zeros((B, X.shape[2]))
            z = h @ self.W + x @ self.U + self.b
            if noise is not None and t in noise:
                z = z + noise[t]
            hn = np.clip(np.tanh(z), -1, 1)
            zs.append(z); hs.append(hn)
            if t >= T and np.abs(hn - h).max() < self.tol:
                h = hn; depth = t + 1; break
            h = hn; depth = t + 1
        self.last_depth = depth
        return h @ self.V + self.c, hs, zs

    def forward(self, X):
        return self.unroll(X)[0]


def mse(y, t):
    return ((y - t) ** 2).mean(1)


def bptt_grads(m, X, Y):
    """Exact BPTT gradients (BASELINE ONLY; never used by forward-only training)."""
    y, hs, zs = m.unroll(X)
    B = len(X); T = len(zs)
    dy = 2 * (y - Y) / (B * Y.shape[1])
    gV, gc = hs[-1].T @ dy, dy.sum(0)
    dh = dy @ m.V.T
    gW, gU, gb = np.zeros_like(m.W), np.zeros_like(m.U), np.zeros_like(m.b)
    for t in reversed(range(T)):
        dz = dh * (1 - np.tanh(zs[t]) ** 2) * (np.abs(np.tanh(zs[t])) < 1)
        x = X[:, t] if t < X.shape[1] else np.zeros((B, X.shape[2]))
        gW += hs[t].T @ dz; gU += x.T @ dz; gb += dz.sum(0)
        dh = dz @ m.W.T
    return [gW, gU, gb, gV, gc]


def dust_grads(m, X, Y, rng, K=16, sigma=0.2, sigma_out=0.05):
    """Sequence Dust: one clean unroll; for each step t perturb z_t (K one-sided draws, centred
    over draws), rerun the whole sequence, credit = final loss; local outer products with clean
    inputs. Readout uses the faithful head estimator on its output."""
    y, hs, zs = m.unroll(X)
    l0 = mse(y, Y); B = len(X); T = len(zs)
    gW, gU, gb = np.zeros_like(m.W), np.zeros_like(m.U), np.zeros_like(m.b)
    fe = 1
    for t in range(T):
        a = rng.standard_normal((K, B, m.W.shape[0]))
        L = np.stack([mse(m.unroll(X, {t: sigma * a[k]})[0], Y) for k in range(K)])
        fe += K
        c = (l0[None] - L); c -= c.mean(0, keepdims=True)
        g = -np.einsum("kb,kbo->bo", c, a) / (K * sigma)
        x = X[:, t] if t < X.shape[1] else np.zeros((B, X.shape[2]))
        gW += hs[t].T @ g / B; gU += x.T @ g / B; gb += g.sum(0) / B
    a = rng.standard_normal((K, B, Y.shape[1]))
    L = np.stack([mse(y + sigma_out * a[k], Y) for k in range(K)])
    c = l0[None] - L; c -= c.mean(0, keepdims=True)
    g = -np.einsum("kb,kbo->bo", c, a) / (K * sigma_out)
    return [gW, gU, gb, hs[-1].T @ g / B, g.sum(0) / B], fe
