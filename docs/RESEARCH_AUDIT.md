> Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2). Audit/literature content is reused; every result cited in PROMETHEAN-full comes from this project's own evidence/ files.

# RESEARCH_AUDIT.md (PROMPT §3–§4)

Audit date 2026-12-02. Read-only throughout. Nothing under `C:\Users\kai99\Desktop\kjk` was modified, apart from the local NEXUS registrations listed at the end.

## 1. Sources audited
| Source | Revision | How read |
|---|---|---|
| SONAPSE-central (`Desktop\kjk\SONAPSE-central`) | `32a69fe` | Campaign II–V reports, `canonical_truth.json`, `completion_ledger.csv` (134 repositories), `registry/REMAINING_WORK.json` |
| SUPERMIX-central (`Desktop\kjk\SUPERMIX-central`) | `a305d3a` | `RESEARCH_INDEX.md`; campaign_ii mirrors SONAPSE-central; `campaign_iv/supermix_eval_sets/FREEZE.json` |
| NEXUS store `data/nexus.db` | live, opened read-only (`mode=ro`) | experiments table |
| Repository clones `data/cache/repos` (83 clones) | per-repo HEADs below | file listings, licences, selected source files |

`canonical_truth.json` (generated 2026-11-29): 266 repositories discovered, 134 relevant, 134 inspected, 1,851 experiment records, 532 unique checkpoint SHA-256s, 18 mechanisms registered.

Live NEXUS counts today: **2,051 completed, 108 failed, 36 queued, 1 running**. The running job is `c4_fact_D_leg1`, a SUPERMIX factorial leg. PROMETHEAN's CPU runs share the machine with it. Wall-clock figures are therefore noisy, which affects the matched-wall-clock protocol.

## 2. Specific programmes the prompt names
| Programme | State in the bank | Evidence | Implication for PROMETHEAN |
|---|---|---|---|
| **TETHER-II common-mode** | Pilot complete (seed 701). 7 seeds queued (`c5_tether2_s702…s708`) | A raw-pixel fallback lifts common-mode accuracy from 1.0% to 90.2%. Disagreement detects corruption with AUROC 0.999. Confidence gating fails. | Pilot only, no claim. PROMETHEAN uses Tether's **donor bank** (below), not the Tether receiver. |
| **Constrained replay CL** | Pilot complete (seed 1). 10 seeds queued (`c5_cl_s1…s10`) | Generative Gaussian replay 0.623 > raw ×10 storage 0.527 > none 0.198 | Re-tested inside PROMETHEAN H7 (`genreplay` arm) |
| **RECURSION dynamics-class** | 2-seed pilot. 20-seed panel queued (`c5_recursion_panel`) | Host saturates on discontinuous systems (RMSE ≈ 7–8 vs 0.3 linear) | RECURSIONCORE study mirrors this design (smooth / spring / switch, with a linear AR(2) control) |
| **SUPERMIX frozen eval sets A–E** | Frozen before scoring: 685 problems, generator sha `e773fb77…`, per-file sha256 in `FREEZE.json`. Unseen-generator scoring queued (`c5_unseen_v89/v93/v93_cns_off`) | — | Text-LM sets are outside PROMETHEAN's current CPU NumPy scope. **Not used and not modified.** |
| Supermix-Tether donor checkpoints | 8 banks (seeds 101–108) × 7 arms, in `data/workspaces/c4_tf/Supermix-Tether/outputs/confirmation/checkpoints` | Schema `supermix-tether-checkpoint-v1`. Each bank has 3 digit experts (ReLU-32, tanh-48, GELU-64), trained with backprop (AdamW, 180 steps) on Tether's split (seed 1729). Bank weights are identical across the 7 arms of a seed (verified). | **Imported via `adapters/supermix/tether_donors.py`.** This is the central-bank reuse path for PLATOSPACE, H9 and the A–J table. |

## 3. Failure audit (NEXUS `failed`, 108 records)
The dominant failure classes come from the record IDs and protocols:
- `original_repo_script` / `retry_*`: native harness failures in about 20 repositories. These include SONAPSE-CONNECTOME, ONEIRIS, ORIGIN, SCX, Supermix-Tether, GenesisEngine, morpheus, NEURO-VIRTUAL, OmniForge and supermix-archimedes.
- `historical_import` of SYMBIOSIS / ANTIPODE artefacts.
- `c3_supermix_breadth`: Expanse-v2 CNS-006, failed three times with retries.
- `c3_native_protocol_replication`: SCX, ORIGIN, morpheus, QuantumBot.

None of these is counted as evidence. Per the prompt, artefacts from failed runs are not treated as success.

## 4. §4 named projects: local inspection
Licence is the first line of the repository's LICENSE file. "Inventoried" means commit, licence and file count were read. "Code read" means source files were opened in this audit.

| Project | Local clone | Commit | Licence | Files | Checkpoint format seen | Status / adapter |
|---|---|---|---|---|---|---|
| SONAPSE-NEXUS | missing | — | — | — | — | not cloned locally; not downloaded |
| SONAPSE-CONNECTOME | yes | a2be712 | MIT | 236 | `.npz` synthetic structural weights + provenance JSON | inventoried |
| SONAPSE-ORIGIN | yes | 888b4ea | MIT | 119 | — | inventoried (native runs failed twice in NEXUS) |
| SONAPSE-RECURSION | yes | 67753d7 | MIT | 89 | JSON results | README and module list read. RECURSIONCORE reimplements the *study design* (dynamics classes, linear control), not its code. |
| SONAPSE-MORPHOGENESIS | yes | 3c1975b | Apache-2.0 | 1567 | — | inventoried |
| SONAPSE-ONEIRIS | yes | 9416755 | MIT | 112 | `models/pixel-encoder.npz` | inventoried. ONEIRICCORE tests its pilot finding (imagination may hurt). |
| SONAPSE-FRACTAL | yes | 34350b3 | MIT | 5 | — | inventoried |
| SONAPSE-SCX | yes | 2c836e2 | MIT | 125 | HDF5 `.scx` (SCX 1.0) | README and module list read. h5py is available. A PROMETHEAN→SCX exporter is future work (UNEP is the lightweight layer). |
| NEUROWEAVE-LAB | yes | 65291a0 | MIT | 17 | — | inventoried |
| NEUROWEAVE-N1 | yes | 1588d0c | MIT | 53 | — | inventoried |
| NEUROWEAVE-ANALOG | missing | — | — | — | — | not available locally |
| NEURO-VIRTUAL | yes | 02d3219 | MIT | 104 | — | inventoried (native runs failed) |
| NEUROGRAFT | yes | 8c2444b | custom terms ("Source terms and distribution boundaries") | 597 | `.pt` (`data/live/checkpoints/ui-verified.pt`) | **not imported**: custom licence not reviewed, and the `.pt` was not inspected |
| Two-Soma-Neuron-Lab | yes | d622687 | GPL | 5 | — | replicated negative in the bank, so excluded. GPL: no code copied. |
| SYNAPSE-X | yes | 8d50806 | MIT | 83 | — | inventoried (rejected in C-III) |
| ODDITY-LAB | yes | bd18af0 | MIT | 9 | — | replicated negative (grafting hurts) |
| FLY-DIAMOND-NEXUS | yes | 0c8d410 | MIT | 137 | — | inventoried (connectome negatives) |
| GenesisEngine | yes | a43099e | MIT | 65 | — | inventoried |
| CausalScope | missing | — | — | — | — | not available locally |
| SUPERMIX-POSEIDON | yes | b92654e | (no LICENSE line) | 519 | — | inventoried; licence unclear, so not imported |
| Supermix-Tether | yes (clone + workspace copy) | 5edc921 | MIT | 309 | `.pt`, schema-versioned, `weights_only=True` safe | **code read** (`tether/data.py`, `model.py`). **Adapter implemented.** |
| TETHER-II | no separate repo | — | — | — | — | lives in SONAPSE-central `campaign_iv/tether_ii.py` |
| supermix-archimedes | yes | 1952cf1 | MIT | 143 | — | inventoried |
| Supermix-expanse | yes | 3fd091e | MIT | 142 | — | inventoried |
| Supermix-Aether | missing as a clone | — | — | — | — | results only, via Campaign II links |
| SUPERMIX-ANTIPODE | yes | 6199ad9 | Apache-2.0 | 253 | — | replicated negative |
| SUPERMIX Studio, OmniForge | missing | — | — | — | — | not available locally |

## 5. Adapters written
| Adapter | Purpose | Safety |
|---|---|---|
| `adapters/supermix/tether_donors.py` | Loads Tether DonorBank experts as NumPy regions, together with their source split IDs and sha256 | `torch.load(weights_only=True)`, schema and shape checks, read-only, provenance recorded |
| `adapters/nexus/register.py` | `NexusStore.upsert_experiment` with duplicate check | Local SQLite only. Never calls sync or upload. Note that `nexus.yaml` has `auto_upload: true` for the **worker**; `upsert_experiment` itself performs no upload (checked in `storage.py`). |
| `adapters/sonapse/` | Read-only reader (`checkpoints.py`) | Reads the NEXUS SONAPSE store: dense recurrent connectomes (48x48 `.npz`), CSR structural weights, and `.scx` HDF5 weight datasets; refuses pickled object arrays (`omni_latest.npz`). The connectomes are reused as fixed recurrent regions in `experiments/transplantation/sonapse_reservoir.py` (central-bank reuse ablation). Feed-forward MLP-compatible SONAPSE checkpoints were not found. |

## 6. Hugging Face
Remote datasets (`Kai9987kai/SUPERMIX-EVIDENCE`, `NEXUS-CROSSRESEARCH` and others) and `SUPERMIX-CHECKPOINTS` were **not downloaded**. Downloads and uploads need the user's approval. The local mirrors were enough for this audit.

## 7. PROMETHEAN registrations in local NEXUS (`upsert_experiment` only)
See `REPRODUCIBILITY.md` for the full list with IDs.
