# REPRODUCIBILITY.md

## Environment
Measured by `scripts/stage0_evidence.py` → `reports/stage0_manifest.json`:
- Windows 11 (10.0.28120), 8 CPUs, no CUDA.
- Python 3.12.10, NumPy 2.4.3, scikit-learn 1.8.0, SciPy 1.17.1, torch 2.11.0+cpu.
- Exact pins are in `requirements-lock.txt`. Torch is needed only for the read-only Tether donor adapter.

Frozen split sha256 values (load_digits, split seed 0):

| Split | sha256 |
|---|---|
| Xtr | `696d6e005e983e88…` |
| Xva | `2adeb0d1dd988612…` |
| Xte | `fcf7e202246368144…` |
| Xan | `d01b2ba38ae7883f…` |

## Commands (run from `PROMETHEAN-Antigravity-Prompt/`)

Install with test dependencies:

```powershell
pip install -e .[test]
```

Run the tests:

```powershell
python -m pytest -q
```

Run all stages; resumable, and skips stages whose evidence exists:

```powershell
python scripts/pipeline.py --stages 0-10
```

Re-run selected stages:

```powershell
python scripts/pipeline.py --stages 6-10 --force
```

Run a single experiment:

```powershell
python experiments/transplantation/h5_platos_key.py --seeds 5
```

Register evidence in NEXUS (local store only, no sync or upload):

```powershell
python scripts/register.py evidence/h5_platoskey_results.json
```

Each experiment writes `evidence/<name>_results.json` containing per-seed values and a manifest: config, hardware, dependency versions, wall-clock and known limitations. Seeds are 0..n−1. Data splits use seed 0 and do not depend on the run seed.

## Pipeline history (honest log)
1. **First run** of `--stages 0-10`:
   - Stages 0–5 completed: stage0, both reference runs, H5, PLATOSPACE bank, H1, bridges, A–J, H2, recursion.
   - 7 later stages were recorded as failed after about 0.05 s with no output.
2. **Re-run by the main session** with `--stages 6-10`: H3/H10, H4, H7, H6, H9, H8 and estimator protocols all completed (`reports/pipeline_rerun.out`).
3. **SONAPSE reservoir** was run separately by the main session.

## Local NEXUS registrations
- **Method:** `NexusStore.upsert_experiment`, project_id `PROMETHEAN-full`, registered 2026-12-02.
- **Scope:** local only. No `nexus sync` and no upload.
- **Log:** `reports/nexus_registration.txt`.

| Evidence file | Experiment ID | Integrity hash (first 16 hex) |
|---|---|---|
| abj_results | promfull_abj_table_4f86b0bc55dc | a56f992ddbb9435c |
| estimator_protocols_results | promfull_estimator_protocols_c976f3beac40 | 76b4bd2444107bdf |
| graft_bridges_results | promfull_graft_bridges_7216f8a0f488 | 840c27a4a1cc3d45 |
| h1_infogap_results | promfull_h1_infogap_70c225ea8b48 | 96b85a173693218a |
| h2_nondiff_results | promfull_h2_nondiff_154d7e5f8aa1 | 53da139d6b952cfd |
| h3_h10_results | promfull_h3_h10_structural_092abb5eb000 | 8e5baa9dd45224c5 |
| h4_paired_results | promfull_h4_paired_ca4e73d7472f | 5d42896bc309e47d |
| h5_platoskey_results | promfull_h5_platoskey_0197e685eb53 | 56890ec5a0c9f058 |
| h6_crossmodal_results | promfull_h6_crossmodal_06c68c296e52 | 3cac00878acc73b6 |
| h7_continual_results | promfull_h7_continual_1fb17946a01e | 94eec10e75d0ec9e |
| h8_imagination_results | promfull_h8_imagination_bcceba1042ea | f84efa532dde1166 |
| h9_multiteacher_results | promfull_h9_multiteacher_363049a9447e | 19e07320c000dd0c |
| mvp_full_dust_results | promfull_mvp_b8239785a440 | a2a4339b8f4627a4 |
| mvp_full_results | promfull_mvp_478064f1e99e | 13866b85cc84d868 |
| platospace_bank_results | promfull_platospace_bank_d04b853083d1 | bcaeed762b17dfe0 |
| recursion_dynamics_results | promfull_recursion_dynamics_3462025f19d8 | eb92a2ae5157bf58 |
| sonapse_reservoir_results | promfull_sonapse_reservoir_fd2cf27a9fd4 | 4e9cb3c4d4451ddb |

## Known sources of non-determinism
- Wall-clock values come from a shared CPU.
- The matched-wall-clock protocol's step counts vary between runs (Dust 2,342 ± 303 steps in 10 s).
- All other quantities are deterministic given the seed, NumPy version and BLAS.
