# TRAINING_REPORT.md

All numbers come from PROMETHEAN-full's own `evidence/*.json`, re-run in this project on 2026-12-02 (CPU only, Windows 11, 8 cores, Python 3.12.10, NumPy 2.4.3; a NEXUS worker was sharing the CPU). Reported as test-split mean ± 95% CI half-width (1.96·sd/√n). Paired differences give the number of seeds > 0. Teachers and donors are backprop-pretrained everywhere. "Forward-only" applies only to PROMETHEAN student, head, adapter and recurrent updates.

## 1. Data and splits
sklearn `load_digits`, which ships with scikit-learn, so nothing was downloaded. Stratified frozen splits, split seed 0:
- 20% test;
- 20% of the remainder as validation;
- 25% of what is left as unlabelled anchors.

Split hashes are in `reports/stage0_manifest.json`; Xte sha256 starts `fcf7e202246368…`. Test data is never used for selection.

## 2. Stage results
| Stage | Experiment | Seeds | Headline |
|---|---|---|---|
| 1 | Reference pipeline, Dust (`mvp_full_dust_results.json`) | 5 | Grafted forward-only head 0.963 ± 0.003. Standalone int8 student 0.957 ± 0.006 at 2,233 B. |
| 1 | Reference pipeline, node perturbation (`mvp_full_results.json`) | 5 | Same pipeline: 0.956 ± 0.004 / 0.954 ± 0.006. |
| 1 | Plato's Key + H5 (`h5_platoskey_results.json`) | 5 | Zero-shot unseen classes 0.714. After consolidation and donor removal 0.740. See PLATOS_KEY_REPRODUCTION. |
| 2 | PLATOSPACE bank (`platospace_bank_results.json`) | 8 | Cross-expert transplant 0.970 vs self 0.976. |
| 3 | H1 information gap (`h1_infogap_results.json`) | 5 | Zero-shot +0.071 over random R. No gain with a trainable head. |
| 3 | Graft bridges (`graft_bridges_results.json`) | 5 | Procrustes 0.889. Attention 0.912. Supervised stitch 0.958. |
| 4 | A–J table (`abj_results.json`) | 5 | See ABLATION_REPORT. |
| 5 | H2 non-differentiable (`h2_nondiff_results.json`) | 5 | Dust beats ES by +4.7 to +8.1 pt (5/5) and is within 1 pt of surrogate backprop. |
| 5 | RECURSIONCORE (`recursion_dynamics_results.json`) | 5 | See §4. |
| 6 | H3/H10 structural (`h3_h10_results.json`) | 5 | See ABLATION_REPORT. |
| 6 | H4 paired pruning (`h4_paired_results.json`) | 5 | See COMPRESSION_REPORT. |
| 7 | H7 continual (`h7_continual_results.json`) | 5 | Replay 0.913. Plasticity rules alone ≈ fine-tune 0.197. |
| 8 | H6 cross-modal (`h6_crossmodal_results.json`) | 5 | No transfer to unseen classes (0.000). |
| 8 | H9 multi-teacher (`h9_multiteacher_results.json`) | 8 | Teachers help only with 100 labels. |
| 8 | SONAPSE reservoir (`sonapse_reservoir_results.json`) | 5 | 0.939, which equals no recurrence. |
| 10 | H8 imagination (`h8_imagination_results.json`) | 5 | Dyna = experience replay. Corrupted model is catastrophic. |
| 10 | Estimator protocols (`estimator_protocols_results.json`) | 5 | Dust is −0.006 to −0.013 behind backprop under matched data, compute and wall-clock (CIs include 0; 1/5 favour Dust). Estimator variance is about half that of node perturbation. |

## 3. Forward-only accounting
- Every forward-only trainer asserts `backward_evals == 0` and counts forward evaluations.
- **H2:** 19,800 forward evaluations per run for Dust and node perturbation, and 19,200 for ES. Surrogate backprop uses 600 forward plus 600 backward passes.
- **Wall-clock (H2, ReLU):** Dust 3.3 s, node perturbation 4.2 s, ES 8.6 s, surrogate 0.29 s. Backprop is about 11× faster per run at this scale.
- **Reference-pipeline E2 heads:** 10,200 forward evaluations each.

## 4. RECURSIONCORE (test RMSE, lower is better; 5 seeds)
| Series | Hold | AR(2) | MLP-Dust | RNN-BPTT | RNN-Dust | RNN-BPTT + ponder |
|---|---|---|---|---|---|---|
| smooth | 0.131 | 0.028 | 0.112 | **0.017** | 0.069 | 0.025 |
| spring | 0.225 | 0.084 | 0.138 | **0.059** | 0.105 | 0.064 |
| switch | 0.760 | 0.633 | 0.238 | 0.208 | 0.244 | **0.203** |

- On smooth and spring series the linear AR(2) control beats the forward-only RNN: Dust RMSE is higher by 0.041 and 0.021 (0/5 seeds favour Dust).
- On the switching series every recurrent or nonlinear model beats AR(2) by more than 0.38.
- Dust-trained RNNs are 0.035–0.052 worse than BPTT (0/5 seeds).
- The ponder halting saturated at the maximum depth of 16 on every series. Adaptive halting never stopped early.

## 5. Live continued training
`src/promethean/runtime/live.py` is owned by the main session. One saved session is `checkpoints/live/promethean_live_nodepert_20261202-230524`:
- **Start:** parent `promethean_seed_nano_dust_s4.npz`, arch 64-10-10.
- **Phase 1:** Dust training, then growth 10→14 hidden.
- **Phase 2:** switch to node perturbation (lr 0.05, batch 64), then 20% representation pruning 14→11.
- **Totals:** 63,665 steps, 2,100,945 forward evaluations, 0 backward.
- **Result:** final val 0.965, test 0.958 float / 0.964 int8 (2,295 B).

This is a single interactive session, not a seeded experiment, so it has no CI and is not evidence for any hypothesis.
