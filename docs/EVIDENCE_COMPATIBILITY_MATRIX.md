# EVIDENCE_COMPATIBILITY_MATRIX.md

> Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2) and updated for PROMETHEAN-full. Bank rows are unchanged from the read-only audit. The PROMETHEAN-full section at the end uses this project's own re-run evidence only.

Built 2026-12-02, read-only, from the local central banks:
- `C:\Users\kai99\Desktop\kjk\SONAPSE-central` @ `32a69fe`
- `C:\Users\kai99\Desktop\kjk\SUPERMIX-central` @ `a305d3a` (its `research/campaign_ii` mirrors SONAPSE-central's; campaign_iv code lives only in SONAPSE-central)

Sources: `research/campaign_ii/BEST_SUPPORTED_MECHANISMS.md`, `campaign_ii/CROSS_ARCHITECTURE_COMPATIBILITY.md`, `campaign_iii/reports/SONAPSE_CORE_RESULTS.md`, `campaign_iv/reports/BEST_SUPPORTED_MECHANISMS.md`, `campaign_iv/reports/INDEPENDENT_REPLICATION_REPORT.md`, `campaign_v/reports/CAMPAIGN_V_SCIENTIFIC_RESULTS.md` and `mechanism_selection_matrix.md`.

Artifact checksums (sha256, first 16 hex characters) of the local evidence files cited below:

| File | sha256[:16] |
|---|---|
| campaign_iv/reports/CAMPAIGN_IV_RESULTS.json | c7fa8006f2791c6b |
| campaign_iv/reports/SUPERMIX_V93_ATTRIBUTION.json | 60427700c585f291 |
| campaign_v/reports/pilot_tether2_seed701.json | 793d068b04bbef93 |
| STUDY_IIA_SONAPSE_MEMORY_REPAIR.json | e05f66c45e5a7b9d |
| STUDY_IIC_ADAPTIVE_PROTOTYPE_MOE.json | cc91450c7bc83053 |
| campaign_iii/reports/effects.json | 1366d19d860a9885 |

Campaign II links point to pinned Hugging Face revisions (`NEXUS-CROSSRESEARCH@9c3986f`). Checkpoint locations are given only where the bank names them. Status in the MVP was "no checkpoint imported". **In PROMETHEAN-full two central-bank sources are imported read-only:** the SUPERMIX-Tether DonorBank experts (`adapters/supermix/tether_donors.py`, `torch.load(weights_only=True)`, MIT @ 5edc921) and the SONAPSE connectome store in NEXUS (`adapters/sonapse/checkpoints.py`, .npz/.scx). See the table at the end.

Classes: **RP** replicated positive · **PP** preliminary positive · **MX** mixed · **NG** negative · **UH** untested hypothesis · **IU** incompatible/unavailable.

| Component (source project) | Experiment / evidence ID | Arch. & training | Data | Baseline → measured effect (CI) | Replication | Compute | Known failure modes | Class | PROMETHEAN subsystem / transfer compatibility | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| Tether specialist reliability (SUPERMIX-TETHER) | C-II [H]; C-IV third panel, partition 3141 | Multi-expert posterior ensemble, backprop | Synthetic digits | Worst recoverable condition +11.9 pt vs IIT [7.6, 16.5], 8/8, p=0.008; 3-Tether vs 3-IIT +14.3 | ×3 panels | Small CPU | Common-mode failure (~0.2% recovery); ECE ≈ 0.20; synthetic | **RP** | Routing / ensemble over grafted regions. Needs ≥2 posterior-producing experts. Compatible later (H9). | Candidate for multi-teacher stage, not MVP |
| TETHER-II independent raw fallback | C-V pilot seed 701 | Tether + independent raw-pixel classifier | Digits | Common-mode acc 1.0% → 90.2%; disagreement AUROC 0.999 | 1 seed (7 queued) | Small | Confidence gate never fires; raw classifier alone ≈ Tether on clean data | **PP** (pilot) | Graft-disagreement signal as PLATOGRAFT confidence estimator | Wait for 7-seed panel |
| Experience replay for CL (shared) | C-IV synthetic frontier + UCI digits | Small MLP, backprop | Split / permuted digits | Split 0.185 → 0.544; permuted 0.561 → 0.744; 10/10 seeds | 10 seeds × 2 settings | Buffer 20/class | Small model/data | **RP** | Baseline that H7 must beat. Same digits family → directly compatible. | **Adopt as CL baseline** |
| Generative per-class Gaussian replay | C-V constrained-replay pilot, seed 1 | MLP | Split digits | 0.623 vs raw replay 10× storage 0.527 vs none 0.198 | 1 seed (10 queued) | 1,280 floats | Pilot only | **PP** | Compact memory for Nano profile | Track |
| Importance-based subgraph protection / hard mask (SONAPSE) | Study II-A; C-IV | Associative matrices / MLP | Synthetic cue recall; split digits | +0.0862 retention vs fixed (8 seeds); C-IV: best old-task 0.629 but plasticity 0.70; dominated by replay | Replicated but demoted | Small | Hurts plasticity | **MX** | PLATOPRUNE importance scores (protection ≈ inverse pruning) | Niche only |
| EWC-style soft anchoring | C-IV | MLP | Digits | Dominated at every λ; λ ≥ 100 diverges | Replicated | Small | — | **NG** | — | Exclude |
| Task-matched recurrent prediction (SONAPSE-RECURSION) | C-II [R]; C-V 2-seed dynamics-class pilot | Recurrent host, backprop | Synthetic dynamical systems | Rollout RMSE 0.00221 vs 0.01707 (32 seeds); saturates on discontinuous/spiking systems (RMSE 7–8 vs 0.3 linear) | Partly replicated; direction flips by probe | Small | Clip saturation; chaotic ≈ hold | **MX** | RECURSIONCORE. Gate by dynamics class. Linear/AR(2) control mandatory. | Adopt with validation gate |
| Context-prototype hard routing (Study II-C) | C-II, 8 paired seeds | MoE with replay | Synthetic domains | +6.68 pt vs dense replay; rotated markers reversed it (−3.87); dispatch 7.40 vs 2.72 s | Fresh seeds: mixed | Slower | Privileged domain markers | **MX** | Routing gates | Exclude until marker-free test |
| Training-data coverage (SUPERMIX v93) | C-IV attribution, panel 5151 | SUPERMIX LM | Task-family generators | New families 5.5% → 74.5%; CNS gates inert (≤1/210 replies change) | Replicated ×2 panels | v93 retrain ~19.5 h | Not unseen-generator | **RP** (for data) / **NG** (for CNS hemispheres) | Lesson for H9: data coverage, not architecture, drove the gain | Note |
| Fly-connectome CNS hemispheres / connectome wiring (FLY-DIAMOND, Archimedes fly core) | C-III, C-IV | Fixed connectome cores | Various | Inert at inference; connectome negatives in C-III | Replicated | — | — | **NG** | MORPHOCORE must not assume biological wiring helps | Exclude as prior |
| Continuing trained states (SONAPSE-ONEIRIS) | C-IV, 5 seeds | World model | Frame prediction | Continuation beats fresh at matched budget (−0.00034, 5/5); plateau after 1200 updates | 5 seeds | Moderate | Long-horizon drift | **PP** | ONEIRICCORE warm start | Use with 1200-update stop |
| Imagination-based planning (ONEIRIS) | C-V utility pilot | World model + planner | Arena | Reactive 100% vs imagined 53% (oracle 91%) | 1 checkpoint | Moderate | Imagination is a net cost | **NG** (pilot) | H8 prior is negative | Test only vs reactive baseline |
| Distillation after disconnection (SONAPSE-SYMBIOSIS) | C-II [S] | Teacher → host | — | Disconnected 0.556 (+0.344 vs isolated); offline distillation 0.538 | 2 seeds | Small | No edge over cached teaching | **PP** | KNOWLEDGECORE / H5 donor-removal protocol | Use protocol; compare vs offline distillation |
| Prioritized replay (NEUROGRAFT) | C-III; C-IV queued | — | — | ~4× sample efficiency | Not replicated (CLI failed twice) | — | Harness failures | **PP** | Replay schedule | Wait |
| Generic grafting (NEUROGRAFT, ODDITY-LAB, Graft-brain) | C-III SONAPSE_CORE_RESULTS | Agent grafting | Agent tasks | ODDITY: grafted agents worse −25.8 to −29.1 pp (24 pairs); Graft-brain: resumed > fresh +1.30 return (3/3, training episodes) | ODDITY replicated negative | Small | Generic grafting hurts | **NG** (ODDITY) / **PP** (Graft-brain resume) | **Directly relevant to H1.** The central bank's prior on generic grafting is negative, which agrees with PROMETHEAN's T-arm result. | Graft only zero-shot/frozen (H1 Z) |
| Two-soma / dual-soma neurons (Two-Soma-Neuron-Lab) | C-IV independent, 20 seeds | Dual-soma units | Held-out | −2.1 to −3.2 pt vs point neuron, CIs exclude 0 | Replicated negative | Small | — | **NG** | Dust-on-dual-soma (DUSTCORE list) is low priority | Exclude |
| QuantumBot, CORTEX-ECCNR plasticity | C-IV | — | — | Nulls replicated | Replicated | — | — | **NG** | — | Exclude |
| ANTIPODE failure-guided learning | C-V | Fine-tuning | — | No failure-guided arm beats positive fine-tuning (0.332 vs 0.317 only with extra data) | Replicated | — | — | **NG** | KNOWLEDGECORE failure-guided replay | Exclude |
| STDP & Hebbian plasticity (SONAPSE family) | mechanism matrix: 16 completed / 16 failed | Various | Various | No matched benefit reported | None | — | 50% failure rate | **UH** | NEUROPLASTIC (H7) | Test vs replay only |
| Neuromodulatory gating, homeostatic scaling, morphogenesis, SCX, MoE, multimodal fusion | mechanism matrix (preliminary, 2–17 completed runs) | Various | Various | Execution counts only, no matched effects | None | — | Elevated failure rates for several | **UH** | Various | Not imported |
| Hugging Face checkpoints (`Kai9987kai/SUPERMIX-CHECKPOINTS`), SUPERMIX frozen eval sets A–E (SUPERMIX-central `1903e55`, FREEZE.json) | C-V | LMs | Text tasks | — | — | GB-scale downloads | Licence/size not audited here | **IU** for now | Text modality for H6/H9. Download requires user approval. | Deferred |

## Consequences for the PROMETHEAN architecture
1. **Admit:** replay as the continual-learning baseline (RP). RECURSION with a dynamics gate and a linear control (MX → conditional). The SYMBIOSIS disconnection protocol for H5.
2. **Graft scope:** both the central bank (ODDITY replicated negative) and PROMETHEAN H1 (trainable-head arm) show no value from grafting with a learnable readout. Keep PLATOGRAFT as a zero-shot bridge to frozen regions only.
3. **Exclude as priors:** dual soma, connectome wiring, EWC, failure-guided curricula, imagination-for-planning (pending H8).
4. Central-bank reuse now works without downloads through two local read-only adapters (Tether donors, SONAPSE connectomes). Both are measured below; neither gives a large effect.

## PROMETHEAN-full: measured compatibility of imported central-bank artefacts
All numbers: this project's `evidence/*.json`, test split, mean ± 95% CI half-width (1.96·sd/√n), paired differences with the count of seeds > 0.

| Imported artefact | Source / licence / checksum | Experiment (evidence file) | Seeds | Effect vs control | Class |
|---|---|---|---|---|---|
| Tether DonorBank experts (ReLU-32, tanh-48, GELU-64), 8 banks seeds 101–108 | Supermix-Tether 5edc921, MIT; sha256 per checkpoint in `reports/stage0_manifest.json` | `platospace_bank_results.json` | 8 | Cross-expert Procrustes transplant 0.970 ± 0.003 vs self 0.976 ± 0.002 and random-R 0.104 ± 0.013 (+0.866 ± 0.012, 8/8) | **RP within project** (8 seeds) |
| Same experts as multi-teacher distillation sources | as above | `h9_multiteacher_results.json` | 8 | Full labels: consensus − labels-only +0.000 ± 0.006 (4/8). 100 labels: +0.106 ± 0.023 (8/8), but −0.002 ± 0.003 vs best single teacher (2/8) | **MX**: teachers help only when labels are scarce; ensembling adds nothing |
| GELU expert as the A–J pipeline donor | as above | `abj_results.json` | 5 | Bank donor vs donor trained in-project: zero-shot E +0.030 ± 0.014 (5/5); F after Dust +0.007 ± 0.003 (5/5) | **PP** (small) |
| 7 SONAPSE connectomes as a fixed recurrent region | NEXUS SONAPSE .npz/.scx store via `adapters/sonapse/checkpoints.py` | `sonapse_reservoir_results.json` | 5 | 0.939 ± 0.006 vs shuffled +0.012 ± 0.005 (5/5), random +0.012 ± 0.004 (5/5), **no recurrence +0.0006 ± 0.002 (4/5)** | **NG for benefit** (only avoids the harm of random recurrence) |
