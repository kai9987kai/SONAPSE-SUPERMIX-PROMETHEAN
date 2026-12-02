"""Bounded, deterministic replay buffer.

* reservoir sampling (uniform over the stream) with a hard capacity -> constrained replay
* optional per-class quota (class-balanced replay)
* failure-guided sampling: priorities from the last observed per-example loss
* deterministic given its seed; state is plain arrays and serialisable to a safe .npz
"""
from __future__ import annotations
import io
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, dim, seed=0, per_class=None):
        self.cap, self.dim = int(capacity), int(dim)
        self.X = np.zeros((self.cap, self.dim)); self.y = np.zeros(self.cap, int)
        self.loss = np.ones(self.cap); self.n = 0; self.seen = 0
        self.per_class = per_class
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def add(self, X, y):
        for x, t in zip(np.atleast_2d(X), np.atleast_1d(y)):
            self.seen += 1
            if self.per_class is not None and np.sum(self.y[:self.n] == t) >= self.per_class:
                same = np.flatnonzero(self.y[:self.n] == t)
                if self.rng.random() < self.per_class / self.seen:
                    i = same[self.rng.integers(len(same))]
                    self.X[i], self.y[i], self.loss[i] = x, t, 1.0
                continue
            if self.n < self.cap:
                i = self.n; self.n += 1
            else:
                i = self.rng.integers(self.seen)
                if i >= self.cap:
                    continue
            self.X[i], self.y[i], self.loss[i] = x, t, 1.0

    def sample(self, k, prioritized=False):
        if self.n == 0:
            raise ValueError("empty buffer")
        if prioritized:
            p = self.loss[:self.n] / self.loss[:self.n].sum()
            idx = self.rng.choice(self.n, size=k, p=p)
        else:
            idx = self.rng.integers(0, self.n, k)
        return idx, self.X[idx], self.y[idx]

    def update_loss(self, idx, losses):
        self.loss[idx] = np.maximum(np.asarray(losses, float), 1e-6)

    def to_bytes(self):
        b = io.BytesIO()
        np.savez_compressed(b, X=self.X[:self.n], y=self.y[:self.n], loss=self.loss[:self.n],
                            meta=np.array([self.cap, self.dim, self.seen]))
        return b.getvalue()

    @classmethod
    def from_bytes(cls, data, seed=0):
        z = np.load(io.BytesIO(data), allow_pickle=False)
        cap, dim, seen = (int(v) for v in z["meta"])
        rb = cls(cap, dim, seed); n = len(z["y"])
        rb.X[:n], rb.y[:n], rb.loss[:n], rb.n, rb.seen = z["X"], z["y"], z["loss"], n, seen
        return rb
