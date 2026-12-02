"""Hard top-k mixture-of-experts router over PROMETHEAN regions (any object with .forward(x)).

The gate is a linear map + softmax; selection is a hard (non-differentiable) top-k, so the router is
trained with the forward-only trainers by treating gate logits as one more perturbable site, or
fitted in closed form. Load statistics are tracked for balance diagnostics.
"""
from __future__ import annotations
import numpy as np
from ..core.nn import softmax


class TopKRouter:
    def __init__(self, n_in, experts, k=1, rng=None):
        rng = rng or np.random.default_rng(0)
        self.experts, self.k = list(experts), int(k)
        self.Wg = rng.standard_normal((n_in, len(self.experts))) * 0.01
        self.bg = np.zeros(len(self.experts))
        self.load = np.zeros(len(self.experts))

    def gates(self, x):
        g = softmax(x @ self.Wg + self.bg)
        top = np.argsort(-g, axis=1)[:, :self.k]
        mask = np.zeros_like(g); np.put_along_axis(mask, top, 1.0, axis=1)
        gk = g * mask
        return gk / gk.sum(1, keepdims=True), top

    def forward(self, x):
        g, top = self.gates(x)
        self.load += np.bincount(top.ravel(), minlength=len(self.experts))
        out = None
        for e, ex in enumerate(self.experts):
            rows = g[:, e] > 0
            if not rows.any():
                continue
            ye = ex.forward(x[rows])
            if out is None:
                out = np.zeros((len(x), ye.shape[1]))
            out[rows] += g[rows, e:e + 1] * ye
        return out

    def fit_gate_closed_form(self, X, best_expert, ridge=1e-2):
        """Ridge regression of one-hot 'best expert' targets -> gate weights (no backprop)."""
        T = np.eye(len(self.experts))[best_expert]
        Xb = np.hstack([X, np.ones((len(X), 1))])
        W = np.linalg.solve(Xb.T @ Xb + ridge * np.eye(Xb.shape[1]), Xb.T @ T)
        self.Wg, self.bg = W[:-1] * 5.0, W[-1] * 5.0

    def balance(self):
        p = self.load / max(1.0, self.load.sum())
        return float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(len(p)))  # normalised entropy
