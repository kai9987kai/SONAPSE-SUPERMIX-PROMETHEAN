"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/structural.py); adapted for PROMETHEAN-full.
MORPHOCORE / PLATOPRUNE (MVP): accept-if-better neurogenesis and representation-aware pruning
of hidden units, with rollback."""
from __future__ import annotations
import numpy as np
from ..alignment.procrustes import cosine


def grow(model, layer, n_new, rng, scale=0.01):
    W, b = model.layers[layer]
    Wn, bn = model.layers[layer + 1]
    model.layers[layer][0] = np.hstack([W, rng.standard_normal((W.shape[0], n_new)) * np.sqrt(2 / W.shape[0])])
    model.layers[layer][1] = np.concatenate([b, np.zeros(n_new)])
    model.layers[layer + 1][0] = np.vstack([Wn, rng.standard_normal((n_new, Wn.shape[1])) * scale])
    return model


def remove_units(model, layer, keep):
    keep = np.sort(np.asarray(keep))
    model.layers[layer][0] = model.layers[layer][0][:, keep]
    model.layers[layer][1] = model.layers[layer][1][keep]
    model.layers[layer + 1][0] = model.layers[layer + 1][0][keep]
    return model


def scores(model, X, layer, method, rng=None, eval_fn=None, ref_out=None):
    W = model.layers[layer][0]
    d = W.shape[1]
    if method == "magnitude":
        return np.linalg.norm(W, axis=0) * np.linalg.norm(model.layers[layer + 1][0], axis=1)
    if method == "random":
        return (rng or np.random.default_rng(0)).random(d)
    if method == "activation":
        return np.abs(model.hidden(X, layer)).mean(0)
    if method == "representation":
        # causal ablation: output-representation distortion when unit i is silenced
        ref = model.forward(X) if ref_out is None else ref_out
        s = np.zeros(d)
        for i in range(d):
            m = np.ones(d); m[i] = 0
            out = model.forward(X, mask={layer: m})
            s[i] = 1 - cosine(out, ref) + np.mean((out - ref) ** 2)
        return s
    raise ValueError(method)


def prune(model, X, layer, frac, method, rng=None):
    s = scores(model, X, layer, method, rng)
    n_keep = max(1, int(round(len(s) * (1 - frac))))
    return remove_units(model.copy(), layer, np.argsort(-s)[:n_keep])
