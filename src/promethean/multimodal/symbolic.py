"""Symbolic/text modality: short strings whose value is a digit ("3+4", "seven", "VII").
Moved here from experiments/multimodal/h6_crossmodal.py (identical behaviour) so other experiments
and the dashboard can reuse the encoder."""
from __future__ import annotations
import numpy as np

VOCAB = "0123456789+-*/ abcdefghijklmnopqrstuvwxyzIVX"
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]
LEN = 6


def expressions(v, rng, n):
    """n random strings whose value is v (sum, difference, product, quotient, word or numeral)."""
    out = []
    while len(out) < n:
        k = rng.integers(5)
        if k == 0:
            a = rng.integers(0, v + 1); s = f"{a}+{v - a}"
        elif k == 1:
            a = rng.integers(v, 10); s = f"{a}-{a - v}"
        elif k == 2:
            ds = [(a, v // a) for a in range(1, 10) if v % a == 0 and v // a < 10] or [(1, v)]
            a, b = ds[rng.integers(len(ds))]; s = f"{a}*{b}"
        elif k == 3:
            ds = [(v * b, b) for b in range(1, 10) if v * b < 10] or [(v, 1)]
            a, b = ds[rng.integers(len(ds))]; s = f"{a}/{b}"
        else:
            s = WORDS[v] if (rng.random() < 0.5 or v == 0) else ROMAN[v]
        out.append(s[:LEN])
    return out


def encode(strs):
    """Position-wise one-hot (LEN x |VOCAB|), flattened. Unknown characters raise ValueError."""
    X = np.zeros((len(strs), LEN * len(VOCAB)))
    for i, s in enumerate(strs):
        for j, ch in enumerate(s[:LEN]):
            X[i, j * len(VOCAB) + VOCAB.index(ch)] = 1
    return X


def decode(X):
    out = []
    for row in np.asarray(X).reshape(len(X), LEN, len(VOCAB)):
        out.append("".join(VOCAB[r.argmax()] for r in row if r.max() > 0))
    return out


def value(s):
    """Ground-truth value of a generated string (used for tests)."""
    if s in WORDS:
        return WORDS.index(s)
    if s in ROMAN[1:]:
        return ROMAN.index(s)
    for op in "+-*/":
        if op in s:
            a, b = (int(t) for t in s.split(op))
            return a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
    return int(s)
