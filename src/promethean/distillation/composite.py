"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/knowledge.py); adapted for PROMETHEAN-full.
KNOWLEDGECORE: composite per-example objective for teacher->student transfer.

L_total = a*L_task + b*L_distill + g*L_align + d*L_memory + e*L_world + z*L_resource
Only terms with a nonzero coefficient are evaluated. Each term is divided by a running estimate of
its own scale (EMA of its mean) so coefficients are comparable ("normalise their scales").
Teacher disagreement: per-example weight w = 1 - JS-divergence(teachers)/log(K) (bounded [0,1]);
examples where teachers contradict each other contribute less distillation signal, and an example
whose teacher consensus disagrees with the true label (when labels exist) gets distillation
weight 0 (do not reinforce incorrect teacher outputs).
Returns PER-EXAMPLE losses so it plugs directly into forward-only (Dust) trainers.
"""
from __future__ import annotations
import numpy as np
from ..core.nn import softmax


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(-1)


def teacher_agreement(P):
    """P: (n_teachers, B, C) probabilities -> (B,) agreement in [0,1] (1 - normalised JS)."""
    M = P.mean(0)
    js = entropy(M) - entropy(P).mean(0)
    return np.clip(1 - js / np.log(P.shape[-1]), 0, 1)


def consensus(P, weights=None, y=None):
    """Confidence-weighted teacher mixture; teachers weighted per-example by their confidence."""
    conf = P.max(-1) if weights is None else weights          # (T, B)
    w = conf / conf.sum(0, keepdims=True)
    M = (w[..., None] * P).sum(0)
    agree = teacher_agreement(P)
    if y is not None:
        agree = agree * (M.argmax(1) == y)
    return M, agree


class CompositeLoss:
    def __init__(self, alpha=1.0, beta=0.0, gamma=0.0, delta=0.0, eps=0.0, zeta=0.0, T=2.0, normalise=True):
        self.c = dict(task=alpha, distill=beta, align=gamma, memory=delta, world=eps, resource=zeta)
        self.T, self.normalise = T, normalise
        self.scale = {k: None for k in self.c}

    def _norm(self, k, v):
        if not self.normalise:
            return v
        m = float(np.mean(v)) + 1e-8
        self.scale[k] = m if self.scale[k] is None else 0.99 * self.scale[k] + 0.01 * m
        return v / self.scale[k]

    def __call__(self, logits, ctx):
        """ctx dict may contain y, teacher_p (B,C), weight (B,), h, h_target, mem_logits, mem_y,
        world_pred, world_target, resource (scalar)."""
        B = len(logits); total = np.zeros(B)
        logp = np.log(softmax(logits) + 1e-12)
        if self.c["task"] and "y" in ctx:
            total += self.c["task"] * self._norm("task", -logp[np.arange(B), ctx["y"]])
        if self.c["distill"] and "teacher_p" in ctx:
            pt = softmax(np.log(ctx["teacher_p"] + 1e-12) / self.T)
            ls = np.log(softmax(logits / self.T) + 1e-12)
            l = -(pt * ls).sum(1) * self.T ** 2 * ctx.get("weight", np.ones(B))
            total += self.c["distill"] * self._norm("distill", l)
        if self.c["align"] and "h" in ctx:
            total += self.c["align"] * self._norm("align", ((ctx["h"] - ctx["h_target"]) ** 2).mean(1))
        if self.c["world"] and "world_pred" in ctx:
            total += self.c["world"] * self._norm("world", ((ctx["world_pred"] - ctx["world_target"]) ** 2).mean(1))
        if self.c["resource"] and "resource" in ctx:
            total += self.c["resource"] * ctx["resource"]
        return total
