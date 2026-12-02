"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/graft.py); adapted for PROMETHEAN-full.
PLATOGRAFT (MVP): donor features -> Procrustes map -> confidence gate -> recipient space,
with optional bounded pulse diffusion over a k-NN graph of recipient units."""
from __future__ import annotations
import numpy as np


class PlatoGraft:
    def __init__(self, amap, gate=1.0, pulse_steps=0, pulse_alpha=0.2, adjacency=None):
        self.amap, self.gate = amap, gate
        self.pulse_steps, self.pulse_alpha = pulse_steps, pulse_alpha
        self.A = adjacency  # row-stochastic (d, d)

    def __call__(self, z_donor, z_recipient=None):
        z = self.amap(z_donor)
        if self.pulse_steps and self.A is not None:
            base = z.copy()
            for _ in range(self.pulse_steps):  # convex mix of stochastic diffusion -> bounded
                z = (1 - self.pulse_alpha) * base + self.pulse_alpha * z @ self.A.T
        if z_recipient is None:
            return z
        return self.gate * z + (1 - self.gate) * z_recipient


def knn_adjacency(W_in, k=4):
    """Graph over recipient hidden units by incoming-weight similarity."""
    F = W_in.T / (np.linalg.norm(W_in.T, axis=1, keepdims=True) + 1e-9)
    S = F @ F.T
    np.fill_diagonal(S, -np.inf)
    A = np.zeros_like(S)
    nn = np.argsort(-S, axis=1)[:, :k]
    for i, row in enumerate(nn):
        A[i, row] = 1.0 / k
    return A
