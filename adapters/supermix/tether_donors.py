"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file adapters/supermix/tether_donors.py); adapted for PROMETHEAN-full.
Read-only adapter: SUPERMIX-Tether DonorBank checkpoints -> NumPy PROMETHEAN regions.

Source: kai9987kai/Supermix-Tether @ 5edc921 (MIT), checkpoint schema `supermix-tether-checkpoint-v1`,
local copies under <NEXUS root>/data/workspaces/c4_tf/Supermix-Tether/outputs/confirmation/checkpoints.
Each seed's bank holds three heterogeneous digit experts: 64-32-10 ReLU, 64-48-10 tanh, 64-64-10 GELU,
trained (AdamW, backprop) on Tether's own split (seed 1729, 60/20/20). The split IDs are embedded in
the checkpoint manifest and returned here so callers can evaluate ONLY on Tether-test images
(never seen by the donors). Safety: torch.load(weights_only=True), schema/shape checks, sha256
recorded, the source directory is never written.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np

DEFAULT_DIR = Path(r"C:\Users\kai99\Desktop\kjk\data\workspaces\c4_tf\Supermix-Tether\outputs\confirmation\checkpoints")
SOURCE = {"repository": "github.com/kai9987kai/Supermix-Tether", "commit": "5edc921", "licence": "MIT"}


def _gelu(z):
    from math import sqrt
    from scipy.special import erf
    return 0.5 * z * (1 + erf(z / sqrt(2)))


ACT = {"relu": lambda z: np.maximum(z, 0), "tanh": np.tanh, "gelu": _gelu}


@dataclass
class Expert:
    W1: np.ndarray; b1: np.ndarray; W2: np.ndarray; b2: np.ndarray; act: str

    def hidden(self, X):
        return ACT[self.act](X @ self.W1 + self.b1)

    def head(self, H):
        return H @ self.W2 + self.b2

    def forward(self, X):
        return self.head(self.hidden(X))


def load_bank(seed: int, directory: Path = DEFAULT_DIR, arm: str = "iit"):
    import torch
    path = Path(directory) / f"seed-{seed}-{arm}.pt"
    raw = path.read_bytes()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if sd.get("schema") != "supermix-tether-checkpoint-v1":
        raise ValueError("unexpected checkpoint schema")
    cfg, st = sd["bank_config"], sd["bank_state"]
    if cfg["input_dim"] != 64 or cfg["num_classes"] != 10 or len(cfg["hidden_sizes"]) != 3:
        raise ValueError("unsupported donor bank config")
    experts = []
    for i, (h, a) in enumerate(zip(cfg["hidden_sizes"], cfg["activations"])):
        W1, b1 = st[f"experts.{i}.0.weight"].double().numpy(), st[f"experts.{i}.0.bias"].double().numpy()
        W2, b2 = st[f"experts.{i}.2.weight"].double().numpy(), st[f"experts.{i}.2.bias"].double().numpy()
        assert W1.shape == (h, 64) and W2.shape == (10, h)
        experts.append(Expert(W1.T.copy(), b1, W2.T.copy(), b2, a))
    split = {k: np.asarray(v) for k, v in sd["dataset_manifest"]["split_ids"].items()}
    meta = {**SOURCE, "file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "seed": seed,
            "hidden_sizes": cfg["hidden_sizes"], "activations": cfg["activations"],
            "split_seed": sd["dataset_manifest"]["split_seed"], "dataset_sha256": sd["dataset_manifest"]["dataset_sha256"]}
    return experts, split, meta


def available_seeds(directory: Path = DEFAULT_DIR):
    return sorted({int(p.name.split("-")[1]) for p in Path(directory).glob("seed-*-iit.pt")})
