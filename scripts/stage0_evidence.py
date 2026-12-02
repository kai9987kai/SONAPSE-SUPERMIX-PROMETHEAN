"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file scripts/stage0_evidence.py); adapted for PROMETHEAN-full.
Stage 0: evidence discovery & freezing. Verifies (read-only) the central-bank checkpoints used by
PROMETHEAN, records their sha256 / source commit / licence / split hashes, checks the frozen
PROMETHEAN digits split for leakage, and writes reports/stage0_manifest.json (atomic)."""
import argparse, sys, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT))
from promethean.runtime.utils import atomic_write_json, assert_disjoint_rows, hardware, rows_hash
from adapters.supermix.tether_donors import load_bank, available_seeds
from promethean.evaluation.data import data

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=1); ap.parse_args()
D = data()
assert_disjoint_rows(D["Xtr"], D["Xte"]); assert_disjoint_rows(D["Xan"], D["Xte"]); assert_disjoint_rows(D["Xva"], D["Xte"])
banks = []
for s in available_seeds():
    _, sp, meta = load_bank(s)
    assert not (set(sp["train"]) & set(sp["test"])) and not (set(sp["validation"]) & set(sp["test"]))
    banks.append(meta)
frozen = {k: hashlib.sha256(D[k].tobytes()).hexdigest() for k in ("Xtr", "Xva", "Xte", "Xan")}
out = {"hardware": hardware(), "central_bank_checkpoints": banks, "promethean_split_sha256": frozen,
       "note": "digits test split (split seed 0) is frozen; duplicate-row leakage check passed"}
print("stage0 ok:", len(banks), "tether banks;", atomic_write_json(ROOT / "reports" / "stage0_manifest.json", out)[:16])
