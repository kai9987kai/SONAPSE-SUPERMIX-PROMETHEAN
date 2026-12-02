# DUST_REPRODUCTION.md

> Method sections ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2). Code paths are PROMETHEAN-full's. **All results below are this project's re-runs** (`evidence/*.json`, project_id `PROMETHEAN-full`).

Status: a **reduced-scale port of the Dust estimator and update rule** to NumPy MLPs, run on CPU (`src/promethean/dust/reference.py`). It is **not** a reproduction of the paper's language-model results. No transformer was trained.

## Sources read (2026-12-02; all returned HTTP 200)
- Paper: https://qlabs.sh/research/dust/
- Appendix: https://qlabs.sh/research/dust/appendix.html
- Reference code: https://github.com/qlabs-eng/dust (MIT). `dust.py` was read in full and treated as ground truth where it disagrees with the paper text.
- Noise challenge: https://github.com/qlabs-eng/noise (README) and https://qlabs.sh/noise
- Not read: `model.py`, `prepare_data.py`, the Noise `train/*/run.py` scripts, or the Noise Adam variant `dust.py`.

## The Dust algorithm, as specified in `dust.py`
| Element | Reference | PROMETHEAN port |
|---|---|---|
| Where the noise goes | Forward hooks add `σ·a` to the output of every `nn.Linear`/`nn.Embedding` (post-matmul). Sites: attn.c_proj, mlp.c_proj ("writers"), mlp.c_fc (hidden), o@l pre-hook, wte, lm_head raw logits (before the 15·tanh soft cap, in 256-column slabs); q/k/v/gate/value-embeds use a local attention recompute. | Output of every linear layer, i.e. hidden pre-activations and raw logits. |
| Noise | `a ~ N(0, I)`, independent per (draw, sequence, token, unit). bf16 on CUDA for direct/head sites. | `N(0, I)`, float64, independent per (draw, example, unit). |
| σ | 0.2 for writers/hidden/wte; o@ 0.2 for layers 0–3 and 0.4 for 4–7; head 0.05; q/k/v/gate/ve 0.05; residual scalars 0.03 (two-sided ES). | 0.2 for hidden layers, 0.05 for the head. |
| Sidedness | One-sided for direct sites. Two-sided only for the gate local estimator and the residual scalars. | One-sided. |
| Reward | Per token: `R_{k,t} = l_t − l_{k,t}` (clean minus perturbed CE). | Per example: same. |
| Baseline | Centred over the `nrep` draws that share one forward chunk: `c_{k,t} = R_{k,t} − mean_j R_{j,t}`. No rank or z-score. The head is centred over the batch axis in code (the paper text says "across draws"). | Centred over the `nrep` draws in the chunk, for every site. The head batch-axis variant is not reproduced. |
| Local error | `ĝ_t = −(1/(Kσ)) Σ_k c_{k,t} a_{k,t}` (paper Eq. 2) | Same. |
| Weight gradient | `G = Σ_{b,t} x_{b,t} ĝ_{b,t}ᵀ` with the clean cached input, ÷ N valid tokens (Eq. 3). No clipping. | `G = Xᵀ ĝ / B`, `g_b = Σ ĝ / B`. |
| Grouping | One group at a time (writer pair per block, then c_fc, then o@, then wte). All groups are estimated from one clean forward at the same θ, followed by one optimiser step. | One layer per group, same single-θ, single-step scheme. |
| Temporal credit | γ = 0 for direct sites. Attention internals use γ = 0.98 (0.99 at 10M/16k) discounted credit. | γ = 0. i.i.d. images have no tokens. |
| Optimiser | `torch.optim.SGD`, momentum 0.95–0.98, no Nesterov, no weight decay. LR 0.225–0.25 (wte ×4000 effective group LR 1000; lambdas 0.03). | SGD, momentum 0.95, dampening 0. LR **0.05**, chosen on the validation split for seed 0 from {0.05, 0.1, 0.25, 0.5} (0.25 and above diverged). |
| Population | K = 256 to 16384, per-site allocation tilted towards early blocks; `nrep` = 2–16 draws per forward. | K = 16 per layer per step, `nrep` = 16. This matches the MVP estimator's budget of 2×8 antithetic forwards per layer per step. |

Not reproduced (transformer- or scale-specific): attention-internal local credit, residual-scalar ES, embedding scatter-add, slab-wise head with soft cap, multi-GPU population split, bf16 noise, the allocation schedule, and the Adam variant (paper Table 7: β1 0.7, β2 0.95).

Implementation note derived from the code: the chunk-mean baseline includes the draw's own reward, so `E[ĝ] = (1 − 1/n)·g`. Our check confirms this. At K = 4096, n = 16, the norm ratio to the exact gradient is **0.941** (theory: 0.9375).

## How it differs from the MVP estimator (`promethean/dust/nodepert.py`)
The MVP estimator is **antithetic node perturbation**, `(L⁺ − L⁻)/(2σ)·ε`, run with Adam at a single σ = 0.05 for all layers. It has no chunk baseline. That is a legitimate node-perturbation baseline, but it is not Dust. Both are kept: `--optimizer nodepert|dust`.

## Diagnostic: estimator vs exact gradient
Single softmax layer, 20→10, B = 64. The exact gradient is computed in a diagnostic only and never used for updates.

| K | cosine(ĝ, ∇) | ‖ĝ‖/‖∇‖ |
|---|---|---|
| 16 | 0.765 | 1.18 |
| 256 | 0.984 | 0.985 |
| 4096 | 0.999 | 0.941 |

Test: `tests/test_dust_ref.py`.

## Re-run in PROMETHEAN-full (`experiments/reference/mvp_digits.py`, 5 seeds, test split)
Same pipeline run twice, once with each forward-only optimiser (`evidence/mvp_full_dust_results.json` vs `mvp_full_results.json`). Teachers A (all classes) and B (classes 0–6) are backprop-pretrained; every update after that is forward-only.

| Quantity | Dust port | Node perturbation |
|---|---|---|
| E2 head on B + Procrustes graft of A, test | 0.963 ± 0.003 | 0.956 ± 0.004 |
| E2 same, unseen classes 7–9 | 0.951 ± 0.012 | 0.925 ± 0.015 |
| E2 random-orthogonal graft, test | 0.961 ± 0.003 | 0.952 ± 0.008 |
| E2 no graft, test | 0.949 ± 0.008 | 0.938 ± 0.007 |
| E2 backprop head (reference) | 0.948 ± 0.005 | 0.948 ± 0.005 |
| E3 standalone student (distil + growth) | 0.960 ± 0.006 | 0.958 ± 0.005 |
| E4 prune 40% representation → recovered | 0.957 ± 0.007 | 0.953 ± 0.007 |
| E5 standalone int8 export | 0.957 ± 0.006 (2,233 B) | 0.954 ± 0.006 (2,315 B) |

Reading: the faithful Dust port matches or slightly beats node perturbation at the same 10,200 forward evaluations, and the forward-only head matches the backprop head. The Procrustes graft beats a random-orthogonal graft by only 0.002 on overall accuracy with a trainable head, so most of the E2 gain over "no graft" is extra capacity, not alignment (see H1).

## Head-to-head estimator study (H2, `evidence/h2_nondiff_results.json`, 5 seeds)
64-64-10 MLP, ~19,800 forward evaluations per run, learning rates chosen on validation.

| Activation | Dust | Node pert. | ES (param.) | Surrogate backprop | Dust − ES | Dust − surrogate |
|---|---|---|---|---|---|---|
| ReLU | 0.959 ± 0.008 | 0.962 ± 0.008 | 0.912 ± 0.011 | 0.953 ± 0.004 | +0.047 ± 0.015 (5/5) | +0.006 ± 0.005 (4/5) |
| Step (non-differentiable) | 0.946 ± 0.009 | 0.929 ± 0.008 | 0.864 ± 0.022 | 0.954 ± 0.005 | +0.081 ± 0.025 (5/5) | −0.008 ± 0.013 (1/5) |
| 4-level quantised | 0.962 ± 0.004 | 0.959 ± 0.004 | 0.907 ± 0.009 | 0.961 ± 0.006 | +0.054 ± 0.010 (5/5) | +0.001 ± 0.008 (2/5) |

Dust beats parameter-space ES in every activation (5/5 seeds). It is not distinguishable from node perturbation except on step units (+0.017 ± 0.013, 4/5), and it is within 1 pt of the surrogate-gradient baseline, which uses backprop and is reported separately.

## Estimator variance and the four matched protocols (`evidence/estimator_protocols_results.json`, 5 seeds)
64-64-10 ReLU. Each cell is the mean cosine to the exact gradient (diagnostic only) over 20 independent estimates at a matched forward budget F per layer, at initialisation (relative variance tr(Var)/‖g‖² in brackets).

| F | Dust | Node perturbation | Parameter ES |
|---|---|---|---|
| 16 | 0.738 (0.69) | 0.624 (1.51) | 0.056 (283) |
| 64 | 0.903 (0.17) | 0.845 (0.39) | 0.114 (70) |
| 256 | 0.968 (0.04) | 0.953 (0.10) | 0.222 (17) |

After 200 Dust steps the ordering is the same (F = 64: 0.856 / 0.776 / 0.114). Dust's chunk-baselined estimator has about half the variance of antithetic node perturbation, and its variance is 2–3 orders of magnitude below parameter-space ES.

| Protocol | Dust | Backprop SGD | Δ (Dust − BP) | Seeds > 0 |
|---|---|---|---|---|
| Matched data (600 steps × 64) | 0.945 ± 0.017 | 0.952 ± 0.009 | −0.007 ± 0.018 | 1/5 |
| Matched compute (BP gets Dust's 6.97 GFLOP = 3,832 steps) | 0.945 ± 0.017 | 0.958 ± 0.004 | −0.013 ± 0.015 | 1/5 |
| Matched parameters | identical architecture in all arms | | | |
| Matched wall-clock (10 s) | 0.959 ± 0.006 (2,342 steps) | 0.966 ± 0.004 (22,413 steps) | −0.006 ± 0.009 | 1/5 |

One Dust step costs about 6.4× the FLOPs of a backprop step (analytic proxy: 6.97 GFLOP vs 1.09 GFLOP for 600 steps). Backprop completes about 9.6× more steps per second. All three Dust − backprop differences have CIs that include 0, but 4 of 5 seeds favour backprop in each protocol.

## Not reproduced
Nothing at language-model scale. Transformer-specific parts listed above are absent. Hyperparameters are a reduced-scale choice, not the paper's.

## The Noise challenge (summary; no code from it was run)
Rules: no autograd and no hand-written backward pass; one epoch; scored by validation CE. The README's Track 1 leaders reach validation CE 3.30–3.41, against a backprop Adam reference of 3.419, using cross-token "two-hop" credit, self-distillation, head transplants, Hadamard-cycle probes in place of random draws (the "Boost → Cut" lineage), and weight-decay schedules ("ANVIL II"). qlabs.sh/noise quotes different, earlier 10M-era numbers. These terms are not defined on the pages read. Candidate ports for PROMETHEAN: **orthogonal/Hadamard draws** (variance reduction, cheap to try on MLPs) and **self-distillation**.
