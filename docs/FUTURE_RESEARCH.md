# FUTURE_RESEARCH.md

Ordered by the expected information per CPU-hour, given the PROMETHEAN-full results.

1. **Plato's Key at LM scale.** Run a small open LM pair (for example two under-1B models) on a factual-recall subset, with layer grid search, chaining, PCA sweeps and dark memories. This needs a user-approved download. It is the only way to test the post's actual claim, since our digits analogue saturates at 93% of self-swap.
2. **H5 when the donor's outputs are unavailable.** Consolidated transplant loses to donor-direct distillation by 17 pt. Test the regime the transplant is meant for: a donor reachable only through intermediate states, or under privacy constraints.
3. **Alignment with frozen readouts only.** H1, the A–J table and the bank study all show that alignment matters zero-shot but vanishes once the head trains. Studies should focus on frozen-recipient settings (plug-in modules, model merging).
4. **Bridges.** Attention (32k params) and the supervised stitch beat Procrustes. Compare them at matched parameters and matched labels, and under anchor scarcity.
5. **Dust at larger widths and depths.** The A–J row B variance (±0.036) and H2's parity with node perturbation leave the advantage of Dust's chunk baseline unproven. Test widths 256–1024 and 3–6 layers, sweeping K and nrep. Repeat the estimator-variance protocol at each scale.
6. **Continual learning.** Replay dominates. Diagnose why homeostatic scaling collapses replay (−0.80), and test whether generative replay's central-bank advantage depends on buffer size.
7. **Recursion.** Halting never fired. Add a ponder cost sweep and a real early-exit criterion. Run the 20-seed dynamics-class panel queued in the bank.
8. **Real second modality for H6** (for example spoken-digit audio). This needs approval for a dataset download.
9. **SONAPSE connectome reuse** on tasks matching what the connectomes were trained for. On digits they are inert.
10. **Statistics.** Use t-intervals, Holm correction and pre-registered primary contrasts for the next panel.
