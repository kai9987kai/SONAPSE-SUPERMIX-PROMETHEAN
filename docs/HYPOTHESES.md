> Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2). Audit/literature content is reused; every result cited in PROMETHEAN-full comes from this project's own evidence/ files.

# HYPOTHESES.md

Rules that apply to every hypothesis:
- ≥5 seeds, paired by seed. The effect is reported as the mean paired difference with a 95% CI (1.96·sd/√n). An effect is *supported* only if the CI excludes 0 **and** the sign holds in ≥4/5 seeds.
- Model selection uses validation data only. The frozen test split (`mvp.data`, split seed 0) is never used for selection.
- Strict forward-only and hybrid/backprop results are reported separately. Teacher pretraining with backprop is a separate claim from whether PROMETHEAN itself uses backprop.
- Compute is matched by forward-evaluation count unless stated otherwise. Wall-clock is reported but not matched.
- **Promotion gate:** supported on ≥2 independent task families before the mechanism enters the production architecture.

Status key: **supported (toy)**, **not supported**, **inconclusive**, **untested**.

| ID | Hypothesis | Null hypothesis H0 | Method / baselines | IV → DV | Main confounds | Success threshold | Falsified if | Cost | Status |
|---|---|---|---|---|---|---|---|---|---|
| H1 | Closed-form alignment + graft improves communication between independently trained regions | Procrustes-aligned graft performs the same as a graft with a random orthogonal map, shuffled anchors, or an unconstrained least-squares adapter | Split-view digits (`h1_infogap.py`): zero-shot frozen recipient head (Z) and trainable Dust head (T); complementary vs redundant donor | map type, donor info → test acc | A trainable head can undo any fixed rotation; extra features vs alignment; anchor leakage (anchors are unlabelled and disjoint from test) | Procrustes − random-orthogonal > 0 with CI excl. 0, in **both** Z and T | Effect ≈ 0 vs random-orthogonal in T, or Procrustes ≤ the unconstrained adapter | <2 min CPU | **Split.** Z: supported vs random/shuffled (+7.1 pt, CI ±2.4), **equal** to lstsq adapter (−0.1). T: not supported (−0.1 / −0.4 pt). Redundant donor: no effect, as predicted. |
| H2 | Activation-perturbation optimisation lets connectomes with non-differentiable ops learn effectively | Dust on a graph with non-differentiable ops (hard gates, spikes, quantised paths) does no better than parameter-space ES at matched forwards, and does worse than surrogate-gradient backprop by > X | MLP + hard-threshold / int-quantised units; arms: Dust ref, node-pert, ES/SPSA, surrogate-gradient BP | optimiser → acc vs forward evals | Population size; σ tuning budget parity | Dust ≥ ES at matched forwards (CI excl. 0) and within 2 pt of surrogate BP | Dust ≤ ES, or gap to surrogate BP > 5 pt | ~10 min | untested |
| H3 | Alignment-guided neurogenesis beats random-init growth | New units initialised from aligned specialist features perform the same as Net2Net/random-init growth at matched steps | Grow a student hidden layer by k units: random, Net2Net split, aligned-donor-PCA init | init → val/test acc after N steps | Growth accepted on val; parameter count matched | +1 pt over Net2Net, CI excl. 0 | ≤ Net2Net | ~5 min | untested |
| H4 | Representation-aware pruning preserves transferable info better than magnitude pruning | Both prune criteria yield equal (a) task acc and (b) post-prune transplant accuracy (B→A head) at equal exported bytes | **Same** network pruned by each criterion (paired); measure acc, Procrustes transplant acc and size | criterion → acc, transplant acc, bytes | Different students per arm (the MVP's flaw); recovery steps | (b) better by ≥2 pt, CI excl. 0 | No difference or worse | ~2 min | **inconclusive.** MVP: rep ≤ mag (0.827 vs 0.856). Dust run: rep > mag (0.933 vs 0.867) but on different networks, so a paired test is needed |
| H5 | Transplanted information can be consolidated into recipient parameters and retained after donor removal | A recipient fine-tuned with transplanted states as targets (then donor removed) is no better on donor-only knowledge (e.g. unseen classes 7–9) than one fine-tuned on the same unlabelled data without transplant | E1 setup; consolidation by forward-only distillation from `head_A(map(h_B))` on unlabelled anchors | consolidation → unseen-class acc without donor | Label leakage via teacher; unlabelled data alone | Unseen-class acc ≥ 30 pt above control, donor removed | ≤ control | ~3 min | untested (next) |
| H6 | Aligned regions exchange task-relevant info across modalities without text | Cross-modal grafts perform the same as random-map grafts on held-out cross-modal tasks | Needs two real modalities; the split-view proxy is only a weak stand-in | — | Proxy ≠ modality | as H1, both Z and T | as H1 | high | untested (blocked: no 2nd modality chosen) |
| H7 | Intermittent global Dust plus continuous local plasticity improves continual learning | Hybrid performs the same as replay-only at matched memory/forwards | Split/permuted digits; arms: replay (central-bank winner), Dust, Dust+Hebbian, Dust+replay | rule → avg acc, forgetting | Replay already dominates (Campaign IV) | Beats replay by ≥2 pt | ≤ replay | ~15 min | untested |
| H8 | Internal simulation/replay produces useful training experience | Agent with imagination performs the same as without at matched env steps | Gridworld; ONEIRIS pilot already shows imagination hurt (53% vs 100% reactive) | imagination → success | Model error | +5 pt success | ≤ reactive | ~30 min | untested; prior evidence negative |
| H9 | A compact student retains capabilities of several heterogeneous teachers | Student performs the same as a parameter-matched student trained on labels only | Multi-teacher distillation at a fixed byte budget | teachers → per-task acc | Label info already sufficient (MVP E3) | +2 pt on ≥2 tasks | ≤ label-only | ~10 min | inconclusive (single teacher: ±1 sd) |
| H10 | A damaged graph recovers via local adaptation + Dust + regeneration | Recovery is the same as plain fine-tuning at matched forwards | Ablate x% of units; arms: none, Dust fine-tune, Dust+regrow | method → acc recovery | Recovery budget | +2 pt over fine-tune | ≤ fine-tune | ~5 min | partial: E4 recovery restores 95–96% for every arm (no regrowth arm yet) |

## H1 detailed result (2026-12-02, `evidence/h1_infogap_results.json`, 5 seeds)
Recipient B sees only the left half of each image (test acc 0.806). The donor sees the right half (complementary, A acc 0.857) or the left half (redundant, A acc 0.812).

| Complementary donor | test acc |
|---|---|
| Z: frozen B head, Procrustes, gate 0.5 (gate chosen on val) | **0.876 ± 0.030** |
| Z: random orthogonal / shuffled anchors (val picks gate 0 → B alone) | 0.806 |
| Z: random orthogonal at forced gate 0.5 | 0.706 ± 0.053 |
| Z: unconstrained ridge least-squares adapter, gate 0.5 | 0.877 ± 0.013 |
| Z: full replacement (gate 1): Procrustes / lstsq / random | 0.588 / 0.717 / 0.082 |
| T: Dust head on [h_B] alone / +Procrustes / +random-orth / +raw h_A | 0.826 / 0.959 / 0.960 / **0.962** |
| T, 100 labels: none / Procrustes / random-orth / raw | 0.742 / 0.878 / 0.883 / **0.900** |

Interpretation:
1. Alignment is necessary **only** when the recipient is frozen and cannot adapt. In that setting Procrustes adds 7.1 ± 2.8 points (5 seeds). It does not beat an unconstrained linear adapter fitted on the same anchors, and the extra constraint costs accuracy under full replacement (0.588 vs 0.717).
2. Once the recipient has a trainable readout, even with only 100 labels, the alignment carries no value. Unmapped donor features are best. The MVP's "random-R erases the effect" is therefore a property of trainable readouts in general, not something caused by redundant donor information.
3. In the redundant-donor control every arm sits at about B's own accuracy, as expected.
4. Revised H1 scope: **"Platonic grafting" is useful as a zero-shot, training-free bridge to frozen recipients.** It is not useful as an inductive bias for trained grafts. This agrees with Plato's Key-style transplantation and with Maiorca et al. 2023. It is not novel.
