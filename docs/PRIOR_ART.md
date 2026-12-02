> Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2). Audit/literature content is reused; every result cited in PROMETHEAN-full comes from this project's own evidence/ files.

# PRIOR_ART.md

Scope: the prior work behind every PROMETHEAN mechanism. Verification column: **read** means the primary source was fetched and read in this programme. **cited** means a standard reference given from the literature, whose content was not re-read in this session and which should be checked before it is used in a manuscript.

**Novelty stance.** Every PROMETHEAN component has close prior art. Combining them is not a contribution in itself. A claim is only worth making where an experiment shows an effect beyond the strongest single-mechanism baseline (see HYPOTHESES.md).

## Forward-only and perturbation learning
| Work | Relation to PROMETHEAN | Verif. |
|---|---|---|
| Q Labs, *Dust* (2026), qlabs.sh/research/dust; code github.com/qlabs-eng/dust | Activation-space perturbation with chunk-centred per-token reward and a local outer-product update. Matches backprop loss at ≤1M-parameter LMs, not at 10–20M. DUSTCORE reference. | read |
| Q Labs, *Noise* challenge, github.com/qlabs-eng/noise | Community improvements: Hadamard/orthogonal draws, cross-token credit, self-distillation. | read (README only) |
| Williams 1992, REINFORCE | The score-function estimator that underlies reward-weighted perturbation. | cited |
| Widrow & Lehr 1990; Flower & Jabri 1993; Werfel, Xie & Seung 2005, "Learning curves for stochastic gradient descent… node perturbation" | Node (activation) perturbation and its variance scaling with network size. This is the MVP `dust.py` estimator. | cited |
| Fiete & Seung 2006, "Gradient learning in spiking neural networks by dynamic perturbation of conductances" | Perturbation learning in spiking/biological circuits. Relevant to H2. | cited |
| Spall 1992 (SPSA); Salimans et al. 2017 (Evolution Strategies) | Parameter-space perturbation baselines. | cited |
| Ren, Kornblith, Liao & Hinton 2023, "Scaling forward gradient with local losses" | Activity-perturbed forward gradients plus local losses. Closest modern prior art to DUSTCORE extensions. | cited |
| Baydin et al. 2022, "Gradients without backpropagation" (forward gradient) | JVP-based forward gradient. Exact directional derivative, not a perturbation. | cited |
| Malladi et al. 2023, MeZO | Zeroth-order fine-tuning of LMs in parameter space. | cited |
| EGGROLL (low-rank ES at scale) | The Dust paper's ES comparison (Table 1). | read (via Dust paper) |
| Hinton 2022, Forward-Forward | An alternative backprop-free local objective. | cited |
| Lillicrap et al. 2016 (feedback alignment); Nøkland 2016 (direct FA) | Backprop-free credit through random feedback. | cited |
| Scellier & Bengio 2017, Equilibrium Propagation | Energy-based local learning. | cited |
| Bellec et al. 2020, e-prop | Eligibility-trace learning in recurrent spiking nets. Relevant to RECURSIONCORE forward-only credit. | cited |
| Whittington & Bogacz 2017; Millidge et al. 2022, predictive coding | Local error neurons approximating backprop. | cited |
| Neftci, Mostafa & Zenke 2019, surrogate gradients | The standard (backprop-based) spiking baseline that H2 must beat or match. | cited |

## Representation alignment and transplantation
| Work | Relation | Verif. |
|---|---|---|
| Huh, Cheung, Wang & Isola 2024, "The Platonic Representation Hypothesis", arXiv:2405.07987 | Representation convergence across models. The mutual-kNN metric used in `alignment.py`. | cited (URL from brief) |
| Hazy Research, "Plato's Key" (2026-11-25), hazyresearch.stanford.edu/blog/2026-11-25-platos-key | Procrustes transplantation of factual-recall hidden states between LMs. **Not yet read in this programme.** PLATOS_KEY_REPRODUCTION.md is blocked on reading it. | pending |
| Schönemann 1966, orthogonal Procrustes | The closed form `R = UVᵀ` used in PLATOSPACE. | cited |
| Lenc & Vedaldi 2015; Bansal, Nakkiran & Barak 2021, model stitching | Stitching layers between networks. The "learned linear adapter" baseline. | cited |
| Moschella et al. 2023, "Relative representations enable zero-shot latent space communication" | Latent communication via anchors. A direct prior for anchor-based transplantation. | cited |
| Maiorca et al. 2023, "Latent space translation via semantic alignment" | Procrustes/affine translation between latent spaces for zero-shot stitching. **Closest prior art to H1's positive zero-shot finding.** | cited |
| Kornblith et al. 2019 (CKA); Raghu et al. 2017 (SVCCA) | Similarity diagnostics. | cited |
| Jha et al. 2025, "Harnessing the universal geometry of embeddings" (vec2vec) | Unpaired embedding translation. Relevant to the shared-space vs pairwise question. | cited |

## Growth, pruning and structural plasticity
| Work | Relation | Verif. |
|---|---|---|
| Chen, Goodfellow & Shlens 2016 (Net2Net); Wei et al. 2016 (network morphism) | Function-preserving growth (`structural.grow`). | cited |
| Mocanu et al. 2018 (SET); Evci et al. 2020 (RigL) | Dynamic sparse training. | cited |
| LeCun et al. 1990 (OBD); Han et al. 2015; Molchanov et al. 2017/2019 (Taylor importance); Frankle & Carbin 2019 (lottery ticket) | Pruning baselines and sensitivity-based importance. "Representation-aware" pruning by causal ablation is a variant of this, not new. | cited |
| Zoph & Le 2017; Liu et al. 2019 (DARTS); Stanley & Miikkulainen 2002 (NEAT) | Architecture search and neuroevolution. | cited |
| Ha, Dai & Le 2017, Hypernetworks | Weight generation. | cited |

## Distillation, continual learning, modularity
| Work | Relation | Verif. |
|---|---|---|
| Hinton, Vinyals & Dean 2015; Romero et al. 2015 (FitNets) | Logit and feature distillation. | cited |
| Kirkpatrick et al. 2017 (EWC); Rolnick et al. 2019 (replay); Shin et al. 2017 (generative replay); Rusu et al. 2016 (progressive nets) | CL baselines. SONAPSE Campaign IV already found replay dominates EWC-style anchoring (see the evidence matrix). | cited |
| Jacobs et al. 1991; Shazeer et al. 2017; Fedus et al. 2022 | Mixture of experts. | cited |
| Jaeger 2001; Maass et al. 2002 | Reservoir computing (RECURSIONCORE baseline). | cited |
| Gu & Dao 2023 (Mamba); Gu et al. 2022 (S4) | Recurrent state-space models. | cited |
| Graves 2016 (ACT); Dehghani et al. 2019 (Universal Transformer) | Adaptive halting. | cited |
| Ha & Schmidhuber 2018; Hafner et al. 2020–2023 (Dreamer) | World models / imagination (ONEIRICCORE). | cited |

## Local biological plasticity
Hebb 1949; Oja 1982; Bienenstock, Cooper & Munro 1982 (BCM); Bi & Poo 1998 (STDP); Izhikevich 2007 and Frémaux & Gerstner 2016 (reward-modulated STDP / three-factor rules); Turrigiano 2008 (homeostatic scaling); Zenke, Poole & Ganguli 2017 (synaptic intelligence). These are cited, standard references.

## What this means for the novelty claims
- H1 (Platonic grafting): zero-shot Procrustes/affine stitching is established prior art (Moschella 2023; Maiorca 2023; Plato's Key). Our split-view result reproduces it at toy scale and adds a negative point: alignment adds nothing once a trainable head exists.
- H2 (forward-only structural learning): node-perturbation learning through non-differentiable operations is old (Fiete & Seung 2006). The open question is efficiency at matched compute, not feasibility.
- H4 (semantic pruning): sensitivity-based importance already exists. Any claim must be about *transferable-representation* retention specifically.
