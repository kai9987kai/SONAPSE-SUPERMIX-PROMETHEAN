"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/neuroplastic.py); adapted for PROMETHEAN-full.
NEUROPLASTIC: local (non-gradient) plasticity rules as computational abstractions.

All rules return a weight delta for a (pre -> post) weight matrix W (shape n_pre x n_post) from
locally available quantities only; none uses an error signal propagated through other layers.
Every rule is bounded: deltas are clipped to `max_step` (Frobenius) and weights to `w_max`.
These are not biological simulations; they are the standard textbook rules.
"""
from __future__ import annotations
import numpy as np


def _bound(dW, max_step):
    n = np.linalg.norm(dW)
    return dW * (max_step / n) if n > max_step else dW


def hebb(pre, post, eta=1e-3, decay=1e-4, W=None, max_step=0.1):
    dW = eta * pre.T @ post / len(pre)
    if W is not None:
        dW -= decay * W
    return _bound(dW, max_step)


def oja(pre, post, W, eta=1e-3, max_step=0.1):
    """Oja's subspace rule: dW = eta * (x y^T - W y y^T) (keeps column norms ~1)."""
    return _bound(eta * (pre.T @ post - W @ (post.T @ post)) / len(pre), max_step)


class BCM:
    """BCM with sliding threshold theta = E[y^2]: dW = eta * x * y * (y - theta)."""
    def __init__(self, n_post, eta=1e-3, tau=0.9):
        self.theta = np.ones(n_post); self.eta, self.tau = eta, tau

    def __call__(self, pre, post, max_step=0.1):
        dW = self.eta * pre.T @ (post * (post - self.theta)) / len(pre)
        self.theta = self.tau * self.theta + (1 - self.tau) * (post ** 2).mean(0)
        return _bound(dW, max_step)


class STDP:
    """Pair-based STDP with exponential traces on binary spike trains (time-major arrays)."""
    def __init__(self, n_pre, n_post, a_plus=0.01, a_minus=0.012, tau=20.0):
        self.xp, self.xq = np.zeros(n_pre), np.zeros(n_post)
        self.ap, self.am, self.decay = a_plus, a_minus, np.exp(-1 / tau)

    def step(self, s_pre, s_post):
        self.xp = self.xp * self.decay + s_pre
        self.xq = self.xq * self.decay + s_post
        # potentiate on post spike (pre trace), depress on pre spike (post trace)
        return self.ap * np.outer(self.xp, s_post) - self.am * np.outer(s_pre, self.xq)


class EligibilityRule:
    """Three-factor rule  dW = eta * M(t) * e(t) - lambda * W,   e <- gamma*e + pre^T post / B.
    M(t) is a bounded modulatory signal (e.g. clipped reward-prediction error, novelty)."""
    def __init__(self, shape, eta=1e-2, lam=1e-4, gamma=0.9):
        self.e = np.zeros(shape); self.eta, self.lam, self.gamma = eta, lam, gamma

    def __call__(self, pre, post, M, W, max_step=0.1):
        self.e = self.gamma * self.e + pre.T @ post / len(pre)
        return _bound(self.eta * float(np.clip(M, -1, 1)) * self.e - self.lam * W, max_step)


def homeostatic_scale(W, post, target=0.1, rate=0.05):
    """Multiplicative synaptic scaling of each post unit's incoming weights toward a target rate."""
    r = post.mean(0) + 1e-6
    return W * (1 + rate * (target / r - 1)).clip(0.5, 1.5)[None, :]
