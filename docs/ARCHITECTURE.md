# ARCHITECTURE.md

![PROMETHEAN overview](promethean_overview.webp)

> Ported from the frozen MVP's ARCHITECTURE.md and rewritten for the PROMETHEAN-full §12 layout.

PROMETHEAN is implemented as a NumPy library (`src/promethean`), a set of experiment scripts that each produce one evidence file, a staged pipeline, read-only adapters to the central banks, and a local dashboard server with live inference and live continued training. It runs on CPU only. GPU, ONNX, WebGPU and WASM back-ends are **not implemented**. The training engine has no UI dependency.

The layout follows the prompt's §12 directory structure. Every subpackage contains working, tested code (no placeholders).

```
src/promethean/
  core/nn.py, core/backprop.py      MLP regions, stable log-softmax losses; backprop BASELINE only
  dust/reference.py                 DUSTCORE: faithful reduced-scale Dust port
  dust/nodepert.py                  node-perturbation baseline (antithetic + Adam)
  alignment/procrustes.py           PLATOSPACE: Procrustes (published full-width), SharedSpace/GPA, RSA, LstsqMap
  platograft/graft.py               PLATOGRAFT: map -> gate -> bounded pulse diffusion
  plasticity/rules.py               NEUROPLASTIC: Hebb, Oja, BCM, STDP, three-factor, homeostasis
  connectome/graph.py               MORPHOCORE typed region graph, rollback, npz+json
  morphogenesis/structural.py       growth / unit removal / pruning criteria
  pruning/platoprune.py             PLATOPRUNE composite importance (loss, representation, alignment,
                                    activation, redundancy, cost) + accept/reject degradation gate
  neurons/units.py                  LIF spiking layer, dual-soma (basal/apical) layer, step/sign units
  memory/replay.py                  bounded reservoir replay, per-class quota, failure-prioritised, serialisable
  routing/router.py                 hard top-k mixture-of-experts router, closed-form gate fit, balance metric
  multimodal/symbolic.py            symbolic-text modality encoder (used by H6)
  runtime/live.py                   live continued training from the latest finished model (engine for train.html)
  distillation/composite.py         KNOWLEDGECORE composite loss, consensus, label gate
  recursion/region.py               RECURSIONCORE
  imagination/gridworld.py          ONEIRICCORE (Dyna)
  compression/export.py             int8 / int4 / low-rank export
  serialization/unep.py             optional §16 UNEP packets
  runtime/utils.py                  atomic writes, logs, budgets, config validation
  evaluation/data.py                frozen digits splits, metrics
  evidence/registry.py              summaries, paired CIs, NEXUS manifests (project_id PROMETHEAN-full)
adapters/supermix, adapters/sonapse, adapters/nexus   read-only SUPERMIX-Tether donor loader; read-only SONAPSE
                                    checkpoint reader (.npz dense/CSR, .scx HDF5); local NEXUS registration
experiments/{reference,alignment,dust,transplantation,continual,multimodal,compression,ablations}/
scripts/pipeline.py                 resumable stages 0-10 from configs/pipeline.json
dashboard/                          static UI fed by scripts/build_dashboard_data.py
```

## How the subsystems compose in the full system (row I of the A–J table)
1. **Regions.** A left-view encoder L is trained in this project. The donor D is loaded from the central bank (the SUPERMIX-Tether GELU expert).
2. **PLATOSPACE.** D→L is fitted in closed form on unlabelled anchor images (published Procrustes).
3. **PLATOGRAFT.** The aligned donor state is concatenated with L's state, optionally after pulse diffusion.
4. **DUSTCORE.** The readout is trained strictly forward-only. **NEUROPLASTIC** adds a three-factor rule between Dust steps (G).
5. **MORPHOCORE.** A grown readout variant is kept only if validation accuracy improves (H).
6. **KNOWLEDGECORE.** The system is distilled into a standalone 64-24-10 student by Dust, then pruned (representation criterion on validation), recovered forward-only and exported as int8 (I). The donor and L are absent at inference.
7. **J** repeats steps 4–6 with backprop as a hybrid reference.

RECURSIONCORE, ONEIRICCORE and UNEP are separate studies. They are **not** wired into the A–J pipeline, and their ablations are marked not applicable there rather than faked.

## Execution model
Everything is batched matrix algebra. Neurons are never Python objects. Structural mutations happen only between training steps and are snapshotted for rollback. Every forward-only trainer counts `forward_evals`, keeps `backward_evals == 0` (asserted in the experiments), and logs each parameter mutation in `audit`.

## Separation of claims
- Teachers (A, B, the Tether experts, text regions) are pretrained with backprop. This is reported as such.
- "Forward-only" applies only to the PROMETHEAN student, head, adapter and recurrent updates.
- The hybrid backprop rows (A, J and the `*_BACKPROP_*` keys) are always reported separately.
