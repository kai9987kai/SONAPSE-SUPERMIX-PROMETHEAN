# NEGATIVE_RESULTS.md

These are PROMETHEAN-full re-runs. "Null" means the paired 95% CI includes 0. Numbers are test accuracy unless stated.

| # | Claim tested | Result | Evidence |
|---|---|---|---|
| 1 | Alignment helps once the readout is trainable (H1) | Procrustes vs random orthogonal after head training: −0.001 ± 0.004. Same after Dust in the A–J table, F vs random R: +0.001 ± 0.005 (2/5). | h1_infogap, abj |
| 2 | Published Procrustes beats a PCA-32 least-squares map | **Worse** on unseen classes: −0.013 ± 0.009 (0/5) | h5_platoskey |
| 3 | Transplant consolidation beats ordinary distillation (H5) | −0.174 ± 0.036 vs donor-direct distillation (0/5) | h5_platoskey |
| 4 | Pulse diffusion improves the graft | +0.001 (A–J), −0.007 (bridges, 5/5 *against* pulse) | abj, graft_bridges |
| 5 | Procrustes is the best bridge | Loses to attention (−0.023, 0/5) and to the supervised stitch (−0.069, 0/5) | graft_bridges |
| 6 | Local plasticity can train the system | Row C 0.111, G-plasticity-only 0.115, about chance. Adding it to Dust: +0.001 (2/5). | abj |
| 7 | Growth helps (H3) | Growth accepted 0/5 in A–J. Donor-aligned units vs random +0.001 (1/5), vs Net2Net −0.002. Wide-from-start is as good as any growth. | abj, h3_h10 |
| 8 | Donor regrowth repairs damage better than fine-tuning (H10) | +0.004 ± 0.008 (2/5). The eligibility rule alone does not repair (0.477). | h3_h10 |
| 9 | Plasticity rules mitigate forgetting (H7) | RM-Hebb / Oja ≈ fine-tune (0.19). Replay + RM-Hebb − replay = 0.000. **Homeostatic scaling breaks replay: −0.797.** | h7_continual |
| 10 | Generative replay beats raw replay | −0.015 ± 0.022 (1/5). The central-bank pilot reported the opposite. | h7_continual |
| 11 | Imagination beats experience replay (H8) | Dyna − replay10 ranges from −0.035 to +0.008 and is never significant. A model with 30% corruption collapses performance. | h8_imagination |
| 12 | Cross-modal transplant transfers unseen classes (H6) | Unseen 0.000 for every map, and 0.000 after consolidation. Seen classes transfer (0.931). | h6_crossmodal |
| 13 | Multi-teacher consensus beats a single teacher (H9) | −0.002 ± 0.003 at 100 labels (2/8). With full labels, consensus − labels-only = 0.000. | h9_multiteacher |
| 14 | Representation- or transfer-aware pruning beats magnitude (H4) | All CIs include 0. The transfer criterion costs A −0.21 (0/5). | h4_paired |
| 15 | Forward-only RNN beats a linear control on smooth dynamics | AR(2) is better: Dust − AR(2) RMSE +0.041 smooth, +0.021 spring (0/5). Dust RNN is worse than BPTT everywhere. | recursion_dynamics |
| 16 | Adaptive halting saves compute | Ponder depth saturated at 16 out of 16 on every series | recursion_dynamics |
| 17 | SONAPSE connectomes add value as a recurrent region | +0.0006 ± 0.002 vs no recurrence (4/5). They only avoid the −0.012 cost of random recurrence. | sonapse_reservoir |
| 18 | Low-rank export saves bytes at Nano scale | The file gets **larger** (3,176 vs 2,723 B) and accuracy drops 4.7 pt | h9_multiteacher |
| 19 | Dust beats node perturbation | ReLU −0.003, quantised +0.003 (both null). Only step units favour Dust: +0.017 ± 0.013 (4/5). | h2_nondiff |
| 20 | Forward-only training is cost-competitive with backprop | Backprop runs about 11× faster per run (H2) and completes about 9.6× more steps in 10 s. At equal wall-clock Dust still trails by 0.006 (row 21). | h2_nondiff, estimator_protocols |
| 21 | Dust matches backprop under matched protocols | Dust − BP: matched data −0.007 ± 0.018, matched compute −0.013 ± 0.015, matched 10 s wall-clock −0.006 ± 0.009. Each is 1/5 seeds in Dust's favour, with the CI including 0. | estimator_protocols |
