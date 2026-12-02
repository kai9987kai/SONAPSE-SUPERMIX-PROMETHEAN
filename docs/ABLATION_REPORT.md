# ABLATION_REPORT.md

Source files:
- `evidence/abj_results.json`: the A–J table, 5 seeds.
- `evidence/h3_h10_results.json`: growth and repair, 5 seeds.
- `evidence/h1_infogap_results.json`, `graft_bridges_results.json`, `h7_continual_results.json` and `h8_imagination_results.json`.

All values are test-set means ± 95% CI.

## A–J table (left-view encoder L + SUPERMIX-Tether GELU donor; digits)
| Row | Configuration | Test acc |
|---|---|---|
| A | Fixed architecture, backprop | 0.968 ± 0.004 |
| B | Fixed architecture, Dust | 0.947 ± 0.036 |
| C | Fixed architecture, local plasticity only | **0.111 ± 0.021** |
| — | L alone (left half-image) | 0.817 ± 0.009 |
| — | Donor alone (bank / trained here) | 0.978 / 0.968 |
| D | Learned adapter + Dust | 0.882 ± 0.034 |
| E | Alignment, zero-shot | 0.937 ± 0.009 (random R 0.817) |
| F | Alignment + Dust | 0.972 ± 0.004 |
| G | F + three-factor plasticity | 0.973 ± 0.003 |
| H | G + growth | 0.973 ± 0.003 (growth accepted 0/5) |
| I | Full system → standalone int8 student (1,360 params, 2,849 B) | 0.969 ± 0.006 |
| J | Hybrid backprop student, int8 | 0.967 ± 0.005 |

### Paired ablations (difference, seeds > 0)
| Comparison | Δ | Seeds > 0 | Verdict |
|---|---|---|---|
| E alignment − random R (zero-shot) | +0.120 ± 0.015 | 5/5 | alignment matters zero-shot |
| F alignment − random R (after Dust) | +0.001 ± 0.005 | 2/5 | **null** |
| F − shuffled-anchor map | +0.002 ± 0.005 | 4/5 | null |
| F − no graft | +0.146 ± 0.016 | 5/5 | donor information matters |
| F − pulse diffusion | +0.001 ± 0.004 | 2/5 | pulse adds nothing |
| F − learned adapter (D) | +0.091 ± 0.032 | 5/5 | Procrustes beats a Dust-trained adapter |
| G − F (plasticity) | +0.001 ± 0.001 | 2/5 | **null** |
| H − G (growth) | 0.000 | 0/5 | growth never accepted |
| I − no distillation | 0.000 ± 0.011 | 3/5 | null |
| I − no pruning | −0.004 ± 0.007 | 2/5 | null |
| I − parameter-matched Dust student (18 hidden) | +0.004 ± 0.004 | 4/5 | marginal |
| F with bank donor − donor trained here | +0.007 ± 0.003 | 5/5 | small gain from central-bank reuse |
| B − A (Dust − backprop) | −0.021 ± 0.034 | 1/5 | Dust is noisier |
| J − I | −0.002 ± 0.005 | 1/5 | forward-only matches hybrid |

Replay, recursion and imagination ablations are not applicable to this pipeline. They are tested separately below.

## H1: information gap (split-view digits)
**Zero-shot, complementary views:**

| Map | Test acc |
|---|---|
| B alone | 0.806 |
| Procrustes | 0.876 ± 0.026 |
| Random orthogonal | 0.806 |
| Least squares | 0.877 |

- Procrustes − random: +0.071 ± 0.024.
- Procrustes − least squares: −0.001 ± 0.019.

**Trainable head, full data** (procrustes, random orthogonal, raw donor features):

| Map | Test acc |
|---|---|
| Procrustes | 0.959 |
| Random orthogonal | 0.960 |
| Raw donor features | 0.962 |

- Procrustes − random: −0.001 ± 0.004.

**Redundant views:** all differences are within ±0.008.

Conclusion: alignment helps only with a frozen readout. With a trainable head, any invertible map of the donor's information is equally good.

## Graft bridges (5 seeds)
| Bridge | Test acc | Gate | Params |
|---|---|---|---|
| Procrustes | 0.889 ± 0.013 | 0.30 | 3,185 |
| Procrustes + pulse | 0.882 ± 0.016 | 0.30 | 3,185 |
| Least squares | 0.877 ± 0.012 | 0.50 | 3,184 |
| MLP adapter | 0.876 ± 0.018 | 0.45 | 7,280 |
| Attention | 0.912 ± 0.008 | 0.50 | 32,256 |
| Supervised stitch (uses labels) | 0.958 ± 0.008 | 0.25 | 3,120 |
| Random orthogonal | 0.806 | 0.00 | 3,072 |

- Procrustes beats least squares by +0.012 ± 0.008 (4/5) and pulse by +0.007 ± 0.003 (5/5).
- It loses to attention by −0.023 (0/5) and to the label-supervised stitch by −0.069 (0/5).

## H3 / H10: growth and repair
**H3 growth.** After Dust training:

| Variant | Test acc |
|---|---|
| Random units | 0.954 |
| Net2Net | 0.957 |
| Donor-aligned | 0.956 |
| Donor random units | 0.939 |
| No growth | 0.952 |
| Wide from start | 0.958 |

- Donor-aligned − random: +0.001 ± 0.004 (1/5).
- Donor-aligned − Net2Net: −0.002 (2/5).

**No growth source beats the others. Being wide from the start is as good as any growth.**

**H10 repair:**

| Variant | Test acc |
|---|---|
| Intact | 0.956 |
| Damaged | 0.493 |
| Dust fine-tune | 0.946 |
| Regrow random | 0.943 |
| Regrow donor | 0.951 |
| Eligibility rule only | 0.477 |

- Donor regrow − fine-tune: +0.004 ± 0.008 (2/5), not significant.
- The three-factor eligibility rule alone does not repair the damage.

## H7: continual learning (class-incremental, 5 tasks)
| Arm | Final acc | Forgetting |
|---|---|---|
| Fine-tune | 0.197 | 0.994 |
| Raw replay | **0.913 ± 0.016** | 0.073 |
| Gaussian generative replay | 0.898 ± 0.015 | 0.091 |
| Reward-modulated Hebb | 0.196 | 0.996 |
| Oja | 0.194 | 0.996 |
| Replay + reward-modulated Hebb | 0.913 | 0.081 |
| Replay + homeostatic scaling | **0.116** | 0.308 |

- Plasticity rules add nothing: replay + reward-modulated Hebb − replay = 0.000 ± 0.023.
- Homeostatic scaling destroys the replay model: −0.797 (0/5).
- Generative replay − raw: −0.015 ± 0.022 (1/5).

## H8: imagination (gridworld, success rate)
- With the correct learned model, Dyna (10 planning steps) beats plain Q-learning by +0.22 to +0.79 at budgets of 300–3,000 steps (5/5), except slip 0.2 at a budget of 3,000 steps (+0.03, 3/5).
- Dyna is never better than replaying the same number of real transitions: Δ ranges from −0.035 to +0.008.
- A model with 30% corrupted transitions collapses success to 0.16–0.24.

**Imagination adds nothing over experience replay, and a wrong model is catastrophic.**
