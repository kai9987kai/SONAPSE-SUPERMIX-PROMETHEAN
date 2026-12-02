"""Non-standard neuron layers.

LIFLayer      leaky integrate-and-fire spiking units, rate-coded output over T steps. Non-differentiable
              (hard threshold + reset): trainable only by perturbation (Dust / node perturbation) or a
              surrogate-gradient baseline.
DualSomaLayer two-compartment neuron: basal drive from the feed-forward input, apical drive from a
              context signal; output = relu(basal) * (1 + tanh(apical)) (bounded multiplicative gate).
step_act / sign_act  hard non-differentiable activations used by H2.
These are computational abstractions, not biophysical models.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class NeuronContract:
    kind: str
    n_in: int
    n_out: int
    differentiable: bool
    state: tuple
    params: int

    def as_dict(self):
        return asdict(self)


def step_act(z):
    return (z > 0).astype(z.dtype)


def sign_act(z):
    return np.sign(z)


class LIFLayer:
    def __init__(self, n_in, n_out, rng, T=8, tau=0.8, v_th=1.0, scale=None):
        self.W = rng.standard_normal((n_in, n_out)) * (scale or np.sqrt(2.0 / n_in))
        self.b = np.zeros(n_out)
        self.T, self.tau, self.v_th = T, tau, v_th

    def forward(self, x, return_trace=False):
        I = x @ self.W + self.b                       # constant input current per sample
        v = np.zeros_like(I); count = np.zeros_like(I); trace = []
        for _ in range(self.T):
            v = self.tau * v + I
            s = (v >= self.v_th).astype(I.dtype)
            v = np.where(s > 0, 0.0, v)                # reset after spike
            count += s
            if return_trace:
                trace.append(s)
        rate = count / self.T                          # in [0, 1], bounded by construction
        return (rate, np.stack(trace)) if return_trace else rate

    def contract(self):
        return NeuronContract("lif", self.W.shape[0], self.W.shape[1], False, ("membrane_v",), self.W.size + self.b.size)


class DualSomaLayer:
    def __init__(self, n_in, n_ctx, n_out, rng):
        self.Wb = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        self.Wa = rng.standard_normal((n_ctx, n_out)) * np.sqrt(1.0 / n_ctx)
        self.bb = np.zeros(n_out); self.ba = np.zeros(n_out)

    def forward(self, x, ctx=None, return_compartments=False):
        basal = np.maximum(x @ self.Wb + self.bb, 0)
        apical = np.zeros_like(basal) if ctx is None else ctx @ self.Wa + self.ba
        out = basal * (1 + np.tanh(apical))            # gate in [0, 2]: bounded modulation
        return (out, basal, apical) if return_compartments else out

    def contract(self):
        return NeuronContract("dual_soma", self.Wb.shape[0], self.Wb.shape[1], True, (),
                              self.Wb.size + self.Wa.size + self.bb.size + self.ba.size)
