"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/backprop.py); adapted for PROMETHEAN-full.
Conventional backpropagation BASELINE ONLY (manual exact gradients). Never imported by
forward-only training code."""
import numpy as np
from ..core.nn import softmax, relu


def grads(model, x, y=None, target_p=None):
    out, acts, pre = model.forward(x, return_all=True)
    p = softmax(out)
    t = target_p if target_p is not None else np.eye(out.shape[1])[y]
    d = (p - t) / len(x)
    gs = []
    for i in reversed(range(len(model.layers))):
        W, _ = model.layers[i]
        gs.append((acts[i].T @ d, d.sum(0)))
        if i:
            d = (d @ W.T) * (pre[i - 1] > 0)
    return gs[::-1]


def train(model, X, y, epochs=30, lr=0.1, bs=64, rng=None, target_p=None, trainable=None):
    rng = rng or np.random.default_rng(0)
    trainable = set(range(len(model.layers))) if trainable is None else set(trainable)
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), bs):
            j = idx[s:s + bs]
            g = grads(model, X[j], y[j] if y is not None else None, None if target_p is None else target_p[j])
            for i, (gW, gb) in enumerate(g):
                if i in trainable:
                    model.layers[i][0] -= lr * gW
                    model.layers[i][1] -= lr * gb
    return model
