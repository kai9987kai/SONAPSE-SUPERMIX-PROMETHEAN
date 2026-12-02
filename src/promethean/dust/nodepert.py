"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/dust.py); adapted for PROMETHEAN-full.
DUSTCORE (MVP): forward-only activation-space perturbation learning.

IMPORTANT: this is a *simplified* activation-perturbation (node-perturbation) estimator in the
spirit of Q Labs' Dust, NOT a faithful reproduction of the published Dust algorithm, whose
paper/appendix/reference code were not reviewed in this run. Per layer l:
   z~ = z + sigma*eps  (antithetic +/-),   delta_hat = E[(L+ - L-)/(2 sigma) * eps]
   g_W = x^T delta_hat / B,  g_b = mean(delta_hat)
Per-example losses give per-example (token-level analogue) credit. Updates use Adam on the
estimated gradient. No exact gradients are computed; every mutation is logged in `audit`.
"""
from __future__ import annotations
import numpy as np
from ..core.nn import relu


class ForwardOnlyTrainer:
    def __init__(self, model, loss_fn, sigma=0.05, n_pert=8, lr=0.01, trainable=None, rng=None,
                 adam=True, frozen_prefix=None):
        self.m, self.loss_fn = model, loss_fn
        self.sigma, self.n_pert, self.lr = sigma, n_pert, lr
        self.trainable = list(range(len(model.layers))) if trainable is None else list(trainable)
        self.rng = rng or np.random.default_rng(0)
        self.adam = adam
        self.state = {}
        self.t = 0
        self.audit = []          # (step, layer, ||dW||)
        self.forward_evals = 0
        self.backward_evals = 0  # stays 0 by construction

    def _run_from(self, li, z_li, acts):
        """Continue a forward pass from layer li's pre-activation."""
        n = len(self.m.layers)
        h = z_li if li == n - 1 else getattr(self.m, 'act', relu)(z_li)
        for j in range(li + 1, n):
            W, b = self.m.layers[j]
            z = h @ W + b
            h = z if j == n - 1 else getattr(self.m, 'act', relu)(z)
        return h

    def estimate(self, x, ctx):
        _, acts, pre = self.m.forward(x, return_all=True)
        self.forward_evals += 1
        out = {}
        for li in self.trainable:
            z = pre[li]
            delta = np.zeros_like(z)
            for _ in range(self.n_pert):
                eps = self.rng.standard_normal(z.shape)
                lp = self.loss_fn(self._run_from(li, z + self.sigma * eps, acts), ctx)
                lm = self.loss_fn(self._run_from(li, z - self.sigma * eps, acts), ctx)
                self.forward_evals += 2
                delta += ((lp - lm) / (2 * self.sigma))[:, None] * eps
            delta /= self.n_pert
            # loss_fn returns per-example losses whose mean is the objective -> divide by B
            out[li] = (acts[li].T @ delta / len(x), delta.mean(0))
        return out

    def step(self, x, ctx):
        g = self.estimate(x, ctx)
        self.t += 1
        for li, (gW, gb) in g.items():
            for k, (p, gr) in enumerate(((self.m.layers[li][0], gW), (self.m.layers[li][1], gb))):
                if self.adam:
                    m, v = self.state.get((li, k), (np.zeros_like(p), np.zeros_like(p)))
                    m = 0.9 * m + 0.1 * gr
                    v = 0.999 * v + 0.001 * gr ** 2
                    self.state[(li, k)] = (m, v)
                    upd = self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
                else:
                    upd = self.lr * gr
                p -= upd
                if k == 0:
                    self.audit.append((self.t, li, float(np.linalg.norm(upd))))
        return g
