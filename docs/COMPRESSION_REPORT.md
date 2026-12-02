# COMPRESSION_REPORT.md

Sources:
- `evidence/h9_multiteacher_results.json`: 8 seeds, Seed/Nano export.
- `evidence/h4_paired_results.json`: 5 seeds, pruning.
- `evidence/mvp_full_dust_results.json` and `abj_results.json`.
- `checkpoints/live/*.json`.

The format is int8 / int4 per-column quantisation, plus optional low-rank factorisation. Loading is pickle-free (`src/promethean/compression/export.py`).

## Seed/Nano export (H9 student 64-?-10, 1,210 params, Dust-trained; 8 seeds)
| Variant | Total bytes | Weights | Quant meta | Topology | Test acc | Peak heap (load + 360 inferences) |
|---|---|---|---|---|---|---|
| float (reference) | — | — | — | — | 0.9705 ± 0.004 | — |
| int8 | 2,723 | 1,184 | 52 | 169 | **0.9705 ± 0.004** | 174.8 kB |
| int8, low-rank r=8 | 3,176 | 848 | 84 | 194 | 0.923 ± 0.019 | 178.2 kB |
| int4 | **2,090** | 592 | 52 | 169 | 0.959 ± 0.005 | 173.1 kB |
| int4, low-rank r=8 | 2,714 | 424 | 84 | 194 | 0.875 ± 0.025 | 178.0 kB |

**int8 loses nothing. int4 costs 1.1 pt.**

Low rank shrinks the weights but grows the total file, because of per-factor metadata and container overhead at this tiny size, and it costs 4.7–8.4 pt. **Do not use low rank at Nano scale.**

Peak RAM is the tracemalloc Python-heap peak, not process RSS.

Other exports in this project:
- **Reference pipeline E5 (Dust):** 2,233 ± 124 B int8, 0.957 ± 0.006, against 0.957 for float.
- **A–J row I:** 2,849 B, 1,360 params, 0.969 ± 0.006.
- **Live session int8:** 2,295 B, test 0.964. Single session, no CI.

## H4: pruning criteria and transplant robustness (paired, 5 seeds)
One hidden layer of A is pruned without recovery. The pruned A then receives Plato's Key transplants from B.

| Fraction | Criterion | A test | Transplant all | Transplant unseen | int8 B |
|---|---|---|---|---|---|
| 25% | magnitude | 0.949 | 0.886 | 0.720 | 5,019 |
| 25% | random | 0.843 | 0.782 | 0.475 | 5,028 |
| 25% | activation | 0.949 | 0.887 | 0.716 | 5,016 |
| 25% | representation | 0.949 | 0.887 | 0.714 | 5,016 |
| 25% | transfer (validation labels) | 0.770 | 0.762 | 0.763 | 5,025 |
| 50% | magnitude | 0.938 | 0.851 | 0.615 | 3,799 |
| 50% | random | 0.534 | 0.503 | 0.196 | 3,814 |
| 50% | activation | 0.919 | 0.862 | 0.677 | 3,800 |
| 50% | representation | 0.936 | 0.865 | 0.682 | 3,802 |
| 50% | transfer | 0.732 | 0.715 | 0.759 | 3,804 |

Paired comparisons against magnitude pruning:
- **Representation − magnitude at 50%, transplant unseen:** +0.067 ± 0.074 (4/5). **The CI includes 0, so this is not significant.**
- **Transfer criterion:** optimises unseen-class transplant, +0.144 ± 0.168 (4/5, not significant), but costs −0.21 pt of A's own accuracy (0/5).
- **At 25%:** no criterion differs from magnitude.

## Pruning inside the forward-only pipeline (reference E4, Dust)
Pruning removes 40% of student units.

| Criterion | Before recovery | After Dust recovery |
|---|---|---|
| Magnitude | 0.867 | 0.956 |
| Representation | 0.933 | 0.957 |
| Random | 0.488 | — |
