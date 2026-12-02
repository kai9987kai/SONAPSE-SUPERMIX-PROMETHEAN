# PLATOS_KEY_REPRODUCTION.md

> Sources and method ported from the frozen MVP. **Results are PROMETHEAN-full re-runs** (`evidence/h5_platoskey_results.json`, `platospace_bank_results.json`, 5 and 8 seeds).

Status: a **reduced-scale analogue** on two small MLPs (sklearn digits). It is **not** a replication of the LLM factual-recall result. No LLM was downloaded or run.

## Sources (read 2026-12-02)
- Cheng, Liu, Yau, Ré, "Plato's Key", Hazy Research blog, 2026-11-25: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key (read in full). The post links no separate paper or code.
- Huh, Cheung, Wang, Isola, "The Platonic Representation Hypothesis", arXiv:2405.07987 (v5). The abstract and §1–3 were read verbatim. Appendix A (the mutual-kNN definition) was read only through a summary, because the page was truncated.

## What the post demonstrates
| Item | Post |
|---|---|
| Models | 12 base LLMs from 8 families, 1.5B–27B (Llama-3.1-8B, Llama-3.2-3B, Mistral-7B, Gemma-2-9B/27B, Qwen2.5-1.5B/7B/14B, Falcon3-7B, DeepSeek-7B, GLM-4-9B, Granite-3.1-2B); 20 pairs |
| Task | Factual recall: 8,800 facts, 16 relations. Only facts both models recall are used, fewer than 5,000 training facts per pair. Train/val/test split by subject. |
| Transplant | The hidden state at the last subject token (the "key") at donor layer ℓA replaces the recipient's at ℓB. (ℓA, ℓB) are chosen by grid search on validation transfer accuracy. |
| Map | `z_B = μ_B + s·R(z_A − μ_A)`, with `R = UVᵀ` from the thin SVD of the centred cross-covariance. Semi-orthogonal between different widths. **No PCA** in the main map. |
| Scale | Global ratio of Frobenius norms of the centred key matrices, meant to "roughly match the recipient's spread". The extracted equation lost its fraction bar. We implement `s = ‖Z̃_B‖_F / ‖Z̃_A‖_F`, the orientation consistent with that stated purpose. A least-squares scale is a separate baseline that the post says underestimates the scale. |
| Headline | Rotation median transfer 41% (34–46%) vs self-swap 55%, i.e. 73% of self-swap. Random/shuffled controls 0.6–2.2%. Other maps rarely beat the rotation (ridge+rescale 4/20 pairs, MLP 1/20, least-squares scale never). Chains A→B→C keep a median 99% of direct transfer. Top-256 PCs keep 74% (16 PCs: 4%). mKNN-selected layers transfer poorly (4.5%). "Dark memories": a rotated donor key recovers 18% of facts the recipient misses (controls ≤ 1.1%). |
| Not claimed | A universal shared space, skill or multi-hop transfer, post-trained or larger models, other modalities, persistent transfer into parameters. |

## Our implementation
- `ProcrustesMap.fit_published` (`src/promethean/alignment/procrustes.py`): full width, no PCA, semi-orthogonal R, norm-ratio scale. Separate modes: PCA-32 + least-squares scale, PCA-32 + norm ratio.
- Tested in `tests/test_platospace.py` (exact recovery of R and s; semi-orthogonality for unequal widths).
- One hidden layer per region, so no layer search (a deviation from the post).

## P1: zero-shot transplant B→A (5 seeds, test split)
B is trained on classes 0–6 only; A on all classes. B's hidden state is mapped into A's space and read by A's head.

| Map | All classes | Unseen 7–9 | Scale s |
|---|---|---|---|
| Published (full width, norm ratio) | 0.886 ± 0.010 | 0.714 ± 0.024 | 1.190 |
| PCA-32 + least-squares scale | 0.888 ± 0.009 | 0.727 ± 0.020 | 1.109 |
| PCA-32 + norm ratio | 0.886 ± 0.009 | 0.716 ± 0.020 | 1.188 |
| Random orthogonal R (same s) | 0.117 ± 0.035 | 0.148 ± 0.050 | — |
| Shuffled anchors | 0.093 ± 0.049 | 0.163 ± 0.080 | — |
| Self-swap A→A (published) | 0.949 ± 0.003 | — | — |

Transfer relative to self-swap: 0.886 / 0.949 = 93%. The post reports 73% median for LLM facts; our toy setting is far easier. Published vs PCA-32 lsq on unseen: −0.013 ± 0.009 (0/5): **the published variant is slightly worse here**, not better. Mutual-kNN (k=10) between A and B on test: 0.741 vs 0.029 for random pairing (`mvp_full_dust_results.json`).

## PLATOSPACE over the central bank (8 Tether banks × 6 directed expert pairs)
Average transplant accuracy: published pairwise 0.970 ± 0.003; PCA-24 0.970; whitened-24 0.972; shared GPA space 0.970 (whitened 0.972); two-hop chain 0.970; random R 0.104; shuffled anchors 0.128; self 0.976. Chain − direct +0.0001 ± 0.0009 (4/8): **chaining loses nothing**, consistent with the post's 99% chain retention. Whitening/GPA differences are all within ±0.002 and not significant.

## H5: persistent transfer (our extension; not in the post)
The transplant is consolidated into B's own weights by forward-only Dust on unlabelled images, after which A and the map are deleted.

| Arm | Unseen 7–9 | All | Known 0–6 |
|---|---|---|---|
| Head-only transplant | 0.718 ± 0.033 | 0.888 ± 0.012 | 0.960 ± 0.008 |
| Full-B transplant | 0.740 ± 0.034 | 0.893 ± 0.010 | 0.957 ± 0.005 |
| Random-R transplant (full) | 0.161 ± 0.070 | 0.124 ± 0.034 | 0.108 ± 0.052 |
| Self-distillation (full) | 0.000 | 0.679 ± 0.004 | 0.967 ± 0.005 |
| Donor-direct distillation (full) | 0.914 ± 0.009 | 0.948 ± 0.004 | 0.963 ± 0.003 |

Paired: full transplant − random +0.579 ± 0.078 (5/5); − self +0.740 ± 0.034 (5/5); **− donor-direct −0.174 ± 0.036 (0/5)**. Knowledge persists after the donor is removed, but ordinary distillation from the donor's outputs is better whenever those outputs are available.

## Not reproduced
No LLM, no factual-recall data, no layer grid search, no "dark memories" analysis. These need a small-LM replication and a user-approved model download.
