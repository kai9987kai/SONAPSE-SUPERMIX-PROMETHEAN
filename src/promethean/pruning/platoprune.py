"""PLATOPRUNE: composite importance of hidden units + accept/reject gate.

importance = w_loss * task-loss sensitivity   (val loss increase when the unit is silenced)
           + w_rep  * representation distortion (1 - cosine of output with/without the unit)
           + w_align* alignment degradation     (change in Procrustes fit error to a reference region,
                                                 if one is given)
           + w_act  * activation frequency      (fraction of val inputs where the unit is active)
           - w_red  * redundancy                (max |corr| with any other unit)
           - w_cost * relative compute cost     (fan-in + fan-out parameters / total)
Every term is z-scored before weighting. All terms use VALIDATION data only.
platoprune() removes the lowest-importance fraction, re-validates the graph, and REJECTS the change
(returns the original model) if validation accuracy drops by more than `max_drop`.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from ..core.nn import xent
from ..morphogenesis.structural import remove_units


def _z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-12)


def importance(model, Xva, yva, layer=0, weights=None, ref_states=None):
    w = {"loss": 1.0, "rep": 1.0, "align": 0.5, "act": 0.25, "red": 0.5, "cost": 0.1, **(weights or {})}
    H = model.hidden(Xva, layer)
    d = H.shape[1]
    ref = model.forward(Xva); l0 = xent(ref, yva)
    loss_s, rep_s, align_s = np.zeros(d), np.zeros(d), np.zeros(d)

    def fit_err(Hm):
        if ref_states is None:
            return 0.0
        X = Hm - Hm.mean(0); Y = ref_states - ref_states.mean(0)
        k = min(X.shape[1], Y.shape[1])
        U, _, Vt = np.linalg.svd(X[:, :k].T @ Y[:, :k])
        return float(np.mean((X[:, :k] @ U @ Vt - Y[:, :k]) ** 2))
    e0 = fit_err(H)
    for i in range(d):
        m = np.ones(d); m[i] = 0
        out = model.forward(Xva, mask={layer: m})
        loss_s[i] = xent(out, yva) - l0
        cos = np.sum(out * ref, 1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref, axis=1) + 1e-9)
        rep_s[i] = 1 - cos.mean()
        align_s[i] = fit_err(H * m) - e0
    act = (H > 0).mean(0)
    C = np.corrcoef(H.T + 1e-9 * np.random.default_rng(0).standard_normal(H.T.shape))
    np.fill_diagonal(C, 0); red = np.nanmax(np.abs(C), 1)
    W_in, W_out = model.layers[layer][0], model.layers[layer + 1][0]
    cost = (W_in.shape[0] + W_out.shape[1]) * np.ones(d) / (W_in.size + W_out.size)
    terms = {"loss": loss_s, "rep": rep_s, "align": align_s, "act": act, "red": red, "cost": cost}
    score = (w["loss"] * _z(loss_s) + w["rep"] * _z(rep_s) + w["act"] * _z(act)
             - w["red"] * _z(red) - w["cost"] * _z(cost))
    if ref_states is not None:
        score = score + w["align"] * _z(align_s)
    return score, terms


@dataclass
class PruneDecision:
    accepted: bool
    kept: list
    val_acc_before: float
    val_acc_after: float
    reason: str
    terms: dict = field(default_factory=dict)


def platoprune(model, Xva, yva, frac, layer=0, max_drop=0.02, ref_states=None, weights=None):
    score, terms = importance(model, Xva, yva, layer, weights, ref_states)
    n_keep = max(1, int(round(len(score) * (1 - frac))))
    keep = np.sort(np.argsort(-score)[:n_keep])
    cand = remove_units(model.copy(), layer, keep)
    # structural invariants
    assert cand.layers[layer][0].shape[1] == cand.layers[layer + 1][0].shape[0] == n_keep
    assert all(np.isfinite(W).all() for W, _ in cand.layers)
    a0 = float((model.forward(Xva).argmax(1) == yva).mean())
    a1 = float((cand.forward(Xva).argmax(1) == yva).mean())
    ok = a0 - a1 <= max_drop
    dec = PruneDecision(ok, keep.tolist(), a0, a1,
                        "accepted" if ok else f"rejected: val drop {a0 - a1:.3f} > {max_drop}",
                        {k: np.asarray(v).round(5).tolist() for k, v in terms.items()})
    return (cand if ok else model), dec
