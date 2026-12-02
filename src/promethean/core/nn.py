"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/nn.py); adapted for PROMETHEAN-full.
Minimal NumPy MLP regions with explicit forward passes."""
from __future__ import annotations
import numpy as np


def relu(x):
    return np.maximum(x, 0)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def xent(logits, y, reduce=True):
    # stable log-softmax (v0.3 fix: the earlier log(p + 1e-12) clamp flattened the loss for
    # confidently-wrong examples, which stalls zero-order estimators in class-incremental training)
    l = -log_softmax(logits)[np.arange(len(y)), y]
    return l.mean() if reduce else l


def soft_xent(logits, target_p, reduce=True):
    l = -(target_p * log_softmax(logits)).sum(1)
    return l.mean() if reduce else l


class MLP:
    """Layers: list of (W, b). ReLU between layers, linear output."""
    def __init__(self, sizes, rng, scale=None):
        self.layers = []
        for i, o in zip(sizes[:-1], sizes[1:]):
            s = scale or np.sqrt(2.0 / i)
            self.layers.append([rng.standard_normal((i, o)) * s, np.zeros(o)])

    @property
    def sizes(self):
        return [self.layers[0][0].shape[0]] + [W.shape[1] for W, _ in self.layers]

    def n_params(self):
        return sum(W.size + b.size for W, b in self.layers)

    def forward(self, x, return_all=False, mask=None):
        acts, pre = [x], []
        h = x
        for i, (W, b) in enumerate(self.layers):
            z = h @ W + b
            pre.append(z)
            h = z if i == len(self.layers) - 1 else getattr(self, 'act', relu)(z)
            if mask is not None and i in mask:
                h = h * mask[i]
            acts.append(h)
        return (h, acts, pre) if return_all else h

    def hidden(self, x, layer=0):
        return self.forward(x, return_all=True)[1][layer + 1]

    def copy(self):
        m = MLP.__new__(MLP)
        m.layers = [[W.copy(), b.copy()] for W, b in self.layers]
        if hasattr(self, 'act'):
            m.act = self.act
        return m

    def signature(self):
        return "x".join(map(str, self.sizes))
