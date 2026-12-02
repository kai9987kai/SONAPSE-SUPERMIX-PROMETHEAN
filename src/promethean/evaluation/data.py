"""Frozen datasets, splits and metrics. Ported from the frozen MVP (experiments/mvp.py data()/acc());
adapted for PROMETHEAN-full.

sklearn `load_digits` (bundled with scikit-learn, no download). Frozen stratified splits with split
seed 0: test 20% (never used for selection), then validation 20% of the rest, then an unlabelled
anchor split 25% of the remainder. KNOWN = classes the "recipient" regions are trained on (0-6).
"""
from __future__ import annotations
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

KNOWN = 7
LEFT = np.array([r * 8 + c for r in range(8) for c in range(4)])   # left half of the 8x8 image
RIGHT = LEFT + 4


def acc(logits, y):
    return float((np.asarray(logits).argmax(1) == y).mean())


def data(split_seed=0):
    d = load_digits()
    X = (d.data / 16.0).astype(np.float64); y = d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=split_seed, stratify=y)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, random_state=split_seed, stratify=ytr)
    Xtr, Xan, ytr, yan = train_test_split(Xtr, ytr, test_size=0.25, random_state=split_seed, stratify=ytr)
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte, Xan=Xan)
