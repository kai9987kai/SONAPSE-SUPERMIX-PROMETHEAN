# SCIENTIFIC_LIMITATIONS.md

1. **Scale.** Every experiment uses 8×8 sklearn digits (or synthetic series, gridworlds or symbolic text) with MLPs of at most about 30k parameters. Neither paper being reproduced (Dust, Plato's Key) is reproduced at its own scale: no transformer, no LLM, and no factual-recall data. Any downloads need user approval, and none was made.
2. **Seeds and statistics.** There are 5 seeds (8 for bank studies) and a normal-approximation CI of 1.96·sd/√n. With n = 5 this CI is anti-conservative; a t-interval would be about 1.4× wider. There is no correction for multiple comparisons across the roughly 100 paired differences reported. Treat single "5/5" results with |Δ| < 0.01 as suggestive only.
3. **Backprop-trained teachers.** Donors, teachers and A/B regions are pretrained with backprop. "Forward-only" applies only to PROMETHEAN's own student, head, adapter and recurrent updates.
4. **Hyperparameters.**
   - The Dust learning rate (0.05) was chosen once, on validation for seed 0.
   - The ES and node-perturbation grids have 3–4 values.
   - The RNN arms and the gridworld agents were not tuned.
   - The backprop baselines use a fixed lr of 0.1.
   - Tuning could change close comparisons (rows 19–20 of NEGATIVE_RESULTS).
5. **Plato's Key scale orientation** (`s = ‖Z̃_B‖/‖Z̃_A‖`) is inferred, because the extracted equation lost its fraction bar. Our regions have a single hidden layer, so layer search, PCA sweeps and the "dark memory" analyses cannot be tested.
6. **Wall-clock and FLOPs.** All timings were taken on a shared CPU while a NEXUS worker was running. FLOP counts are an analytic proxy (2·m·n per matmul), not hardware counters. Peak RAM is the tracemalloc heap, not RSS.
7. **Cross-modal test (H6).** The second modality is a synthetic symbolic-text encoding generated in code. A real text or audio modality was not available without downloads.
8. **Central-bank reuse** is limited to the SUPERMIX-Tether digit experts and the SONAPSE connectomes. The SONAPSE connectomes were trained on SONAPSE tasks, not digits, and their spectral radius was normalised to 0.9.
9. **Pipeline integrity.** In the first full pipeline run, 7 stages failed immediately (about 0.05 s, no output). Stages 6–10 were then re-run by the main session. The cause was not diagnosed in this document. Every reported number comes from a completed run with its own manifest.
10. **Not implemented:** GPU, ONNX, WebGPU and WASM back-ends; SCX export (UNEP is the lightweight substitute); the SUPERMIX frozen text evaluation sets (out of scope and left unmodified).
