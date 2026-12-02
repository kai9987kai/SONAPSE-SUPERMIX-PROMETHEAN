"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/dust_ref.py); adapted for PROMETHEAN-full.
DUSTCORE reference mode: a faithful *reduced-scale* port of the Q Labs Dust estimator to NumPy MLPs.

Ground truth: qlabs-eng/dust `dust.py` (MIT) and the paper/appendix at qlabs.sh/research/dust
(read 2026-12-02; see DUST_REPRODUCTION.md). What is kept from the reference:

* Activation noise added to the OUTPUT of each linear map (post-matmul, i.e. the pre-activation
  of hidden layers and the raw logits of the head), one independent N(0, I) draw per
  (draw, example, unit).                                                     [dust.py forward hooks]
* One-sided draws (no antithetic pairs) for direct sites.                     [dust.py]
* Per-example ("per-token") reward R_k = l_clean - l_k, centred over the nrep draws that share
  one forward chunk: c_k = R_k - mean_j R_j = mean_j l_j - l_k. No rank / z-score transform.
* Local error ghat = -(1 / (K sigma)) * sum_k c_k a_k  (paper Eq. 2), gamma = 0 (no temporal credit
  is meaningful for i.i.d. images).
* Weight gradient G = sum_b x_b ghat_b^T with the CLEAN cached input, divided by N (paper Eq. 3).
* Sites perturbed one group at a time (here: one layer per group), all estimated from ONE clean
  forward at the same theta, followed by ONE optimiser step.
* sigma = 0.2 for hidden/writer sites, 0.05 for the head; SGD with momentum (no Nesterov, no wd).

What is NOT reproduced (no transformer here): attention-internal local credit (q/k/v/gate/value
embeddings, gamma-discounted credit), residual-scalar two-sided ES, embedding scatter-add, head
slab-wise evaluation and soft-cap, multi-GPU population splitting, bf16 noise, the Adam variant.
Population sizes are scaled down for CPU. This is a reduced-scale reproduction of the estimator
and update rule, not of the paper's language-model results.
"""
from __future__ import annotations
import numpy as np
from ..core.nn import relu


class DustTrainer:
    def __init__(self, model, loss_fn, sigma_hidden=0.2, sigma_head=0.05, K=16, nrep=16, lr=0.1,
                 momentum=0.95, trainable=None, rng=None, sigmas=None):
        assert K % nrep == 0, "population K must be a multiple of draws-per-forward nrep"
        self.m, self.loss_fn = model, loss_fn
        n = len(model.layers)
        self.trainable = list(range(n)) if trainable is None else list(trainable)
        self.sigmas = sigmas or {li: (sigma_head if li == n - 1 else sigma_hidden) for li in range(n)}
        self.K, self.nrep, self.lr, self.mom = K, nrep, lr, momentum
        self.rng = rng or np.random.default_rng(0)
        self.buf = {}
        self.t = 0
        self.audit = []
        self.forward_evals = 0     # counted in units of single-batch forwards (a chunk of nrep counts nrep)
        self.backward_evals = 0    # 0 by construction

    def _run_from(self, li, z):
        n = len(self.m.layers)
        h = z if li == n - 1 else getattr(self.m, 'act', relu)(z)
        for j in range(li + 1, n):
            W, b = self.m.layers[j]
            z = h @ W + b
            h = z if j == n - 1 else getattr(self.m, 'act', relu)(z)
        return h

    def estimate(self, x, ctx):
        _, acts, pre = self.m.forward(x, return_all=True)
        l_clean = self.loss_fn(pre[-1], ctx)                      # (B,)
        self.forward_evals += 1
        B = len(x)
        ctx_rep = np.concatenate([ctx] * self.nrep, 0)
        out = {}
        for li in self.trainable:
            z, s = pre[li], self.sigmas[li]
            ghat = np.zeros_like(z)
            for _ in range(self.K // self.nrep):
                a = self.rng.standard_normal((self.nrep,) + z.shape)
                zz = (z[None] + s * a).reshape(self.nrep * B, -1)
                lk = self.loss_fn(self._run_from(li, zz), ctx_rep).reshape(self.nrep, B)
                self.forward_evals += self.nrep
                R = l_clean[None] - lk
                c = R - R.mean(0, keepdims=True) if self.nrep > 1 else R
                ghat += np.einsum("kb,kbo->bo", c, a)
            ghat *= -1.0 / (self.K * s)
            out[li] = (acts[li].T @ ghat / B, ghat.sum(0) / B)
        return out

    def step(self, x, ctx):
        g = self.estimate(x, ctx)
        self.t += 1
        for li, (gW, gb) in g.items():
            for k, (p, gr) in enumerate(((self.m.layers[li][0], gW), (self.m.layers[li][1], gb))):
                v = self.buf.get((li, k))
                v = gr.copy() if v is None else self.mom * v + gr     # torch SGD momentum (dampening 0)
                self.buf[(li, k)] = v
                upd = self.lr * v
                p -= upd
                if k == 0:
                    self.audit.append((self.t, li, float(np.linalg.norm(upd))))
        return g
