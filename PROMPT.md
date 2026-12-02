# MASTER DEVELOPMENT PROMPT — SONAPSE-SUPERMIX PROMETHEAN

## 1. Mission

Act as a principal AI research scientist, computational neuroscientist, machine-learning engineer, software architect and experimental research engineer.

Design, implement, train, evaluate and document a fundamentally integrated experimental artificial intelligence architecture named:

**SONAPSE-SUPERMIX-PROMETHEAN**

Full title: **PROMETHEAN — Platonic Representation Optimisation through Multimodal Evolution, Transplantation, Hebbian Adaptation and Emerging Adaptive Networks.**

The objective is to develop a new family of artificial intelligence models combining:

- Forward-only neural optimisation and activation-space perturbation learning.
- Platonic representation alignment and cross-model latent knowledge transplantation.
- Synthetic graft neurons and multimodal specialist integration.
- Dynamic connectome topology, recursive neural computation and computational imagination.
- Knowledge distillation, experience replay and continual learning.
- Neurogenesis, synaptic pruning and neuromodulation.
- Quantisation, adaptive computation, failure-guided learning and progressive knowledge consolidation.

Use the accumulated research, experimental results, datasets, trained models, checkpoints and evidence from the entire SONAPSE and SUPERMIX research programmes.

Do not merely create a wrapper around existing models. Develop a coherent neural architecture capable of acquiring, exchanging, processing, consolidating and adapting knowledge internally.

The principal research question is:

> Can independently trained heterogeneous neural systems exchange and consolidate meaningful internal representations, learn through forward-only optimisation, and dynamically restructure their computational topology while maintaining or improving task performance?

The long-term ambition is a compact, adaptable, multimodal intelligence architecture that can operate independently of its original teacher models.

---

## 2. Mandatory external research

Before implementing the architecture, inspect and understand the following primary research sources. Verify that all URLs, publications, repositories and implementation details are authentic and current; if an entry is unavailable, locate the primary source rather than inventing details.

### Q Labs — Dust

- Research: https://qlabs.sh/research/dust/
- Technical appendix: https://qlabs.sh/research/dust/appendix.html
- Reference implementation: https://github.com/qlabs-eng/dust
- Noise optimisation challenge: https://github.com/qlabs-eng/noise
- https://qlabs.sh/noise

Investigate activation-space rather than parameter-space perturbations, zeroth-order optimisation, population-based gradient estimation, token-level credit assignment, reward-weighted perturbations, local outer-product weight updates, efficient batched perturbations, variance reduction, perturbation allocation, computational efficiency relative to backpropagation, SGD and Adam-style optimisation using estimated gradients, and subsequent improvements demonstrated by the Noise challenge.

Implement a faithful reference reproduction before developing SONAPSE-specific extensions. Do not describe ordinary evolutionary mutation or random weight search as Dust.

### Stanford Hazy Research — Plato's Key

- Primary research: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Related foundational research: https://arxiv.org/abs/2405.07987

Investigate the Platonic Representation Hypothesis, cross-model representation similarity, internal factual-recall representations, hidden-state transplantation, orthogonal Procrustes alignment, singular value decomposition, global representation scaling, layer selection, cross-model causal interventions, dimensionality reduction, shared anchor representations, chained latent transformations, and recovery of representations that recipient models cannot independently recall.

Distinguish demonstrated research findings from speculative extensions. Specifically, Plato's Key does not establish unrestricted knowledge transplantation, general skill transfer or universal multimodal representation alignment. These are hypotheses for PROMETHEAN to investigate.

### Additional research

Review relevant prior work in model stitching, latent communication, neural network morphisms, knowledge distillation, evolution strategies, node perturbation learning, forward-forward learning, feedback alignment, direct feedback alignment, equilibrium propagation, e-prop, predictive coding, reservoir computing, dynamic sparse training, RigL, mixture-of-experts architectures, continual learning, progressive neural networks, neural architecture search, hypernetworks, recurrent state-space models, Hebbian learning and STDP, reward-modulated plasticity, surrogate-gradient spiking networks, and universal representation alignment.

Produce a cited research and prior-art review. Never claim novelty solely because multiple existing techniques have been combined.

---

## 3. Mandatory reuse of central research banks

Primary repositories:

- https://github.com/kai9987kai/SUPERMIX-central
- https://github.com/kai9987kai/SONAPSE-central
- Primary account: https://github.com/kai9987kai
- Hugging Face: https://huggingface.co/Kai9987kai

Discover and inspect the existing local repository clones before downloading additional copies. Locate the existing `nexus-research` infrastructure.

**DO NOT REBUILD THE CENTRAL RESEARCH INFRASTRUCTURE.**

Reuse its existing research registries, experiment manifests, artifact importers, evidence archives, benchmark definitions, checkpoint discovery, campaign schedulers, reproducibility tools, Hugging Face synchronisation, longitudinal experiment tracking, dataset management, evaluation protocols and provenance records.

Inspect all relevant completed experiments, failed experiments, pending replications and unresolved research questions. Prioritise experimentally supported mechanisms over untested project descriptions.

Review recent TETHER-II common-mode experiments, constrained replay, RECURSION dynamics-class studies, SUPERMIX frozen evaluation sets and subsequent replications where available.

Do not treat failed experiments as successful simply because they generated artifacts.

### Research ingestion requirements

Create a compatibility and evidence matrix recording:

- Source project, source commit, experiment identifier and architecture.
- Training method, dataset, checkpoint location and artifact checksum.
- Baseline performance, measured improvement, confidence intervals and replication status.
- Computational requirements, licensing, transfer compatibility and known failure modes.

Classify candidate components as replicated positive evidence, preliminary positive evidence, mixed evidence, negative evidence, untested hypothesis, or incompatible/unavailable.

Use this matrix to determine which components enter the production research architecture. Do not import every checkpoint indiscriminately.

---

## 4. Existing project integration

Investigate and reuse suitable implemented components from the following projects, including newer projects discovered through the central repositories.

### SONAPSE family

- SONAPSE-NEXUS
- SONAPSE-CONNECTOME
- SONAPSE-ORIGIN
- SONAPSE-RECURSION
- SONAPSE-MORPHOGENESIS
- SONAPSE-ONEIRIS
- SONAPSE-FRACTAL
- SONAPSE-SCX
- NEUROWEAVE-LAB
- NEUROWEAVE-N1
- NEUROWEAVE-ANALOG
- NEURO-VIRTUAL
- NEUROGRAFT
- Two-Soma-Neuron-Lab
- SYNAPSE-X
- ODDITY-LAB
- FLY-DIAMOND-NEXUS
- GenesisEngine
- CausalScope

### SUPERMIX family

- SUPERMIX-POSEIDON
- SUPERMIX-TETHER
- TETHER-II
- SUPERMIX-ARCHIMEDES
- SUPERMIX-EXPANSE
- SUPERMIX-AETHER
- SUPERMIX-ANTIPODE
- SUPERMIX Studio
- OmniForge
- Existing SUPERMIX specialist models, multimodal prediction models, model routing and grafting systems, and training and distillation experiments.

Project names are discovery targets, not proof that specific implementations exist. Inspect actual source code and checkpoint formats. Use adapters where needed. Preserve upstream behaviour. Do not overwrite existing projects or modify frozen evaluation sets.

---

## 5. PROMETHEAN architecture

Construct a modular but deeply integrated heterogeneous neural system with the following subsystems.

### A. Platonic Neural Representation Space — PLATOSPACE

Develop an internal representation-alignment engine that discovers compatible latent representations across independently trained models.

For paired donor and recipient representations, fit:

`Z_B ≈ s × (Z_A − μ_A) × R + μ_B`

Where `Z_A` is the donor representation, `Z_B` is the recipient representation, `μ_A` and `μ_B` are training-set means, `R` is an orthogonal alignment matrix, and `s` is a fitted global scale.

For equal-dimensional centred representations X and Y, compute the thin SVD:

`XᵀY = UΣVᵀ`

Then:

`R = UVᵀ`

For the least-squares scaling variant:

`s = trace(Σ) / ||X||²_F`

Implement the original published scaling procedure separately where it differs from this variant.

Handle differing dimensions through explicitly evaluated PCA, shared subspaces, partial isometries or other justified projections. Never silently pad incompatible representations and describe them as successfully aligned.

Implement:

- Paired anchor extraction, layer discovery and Procrustes fitting.
- PCA-based compression, low-rank transformation and whitening experiments.
- Alignment quality diagnostics, mutual nearest-neighbour analysis and representation similarity analysis.
- Cross-model intervention testing and alignment uncertainty estimation.
- Versioned alignment serialization, transformation caching and alignment invalidation after topology changes.

Test whether a common latent space can emerge across several independently trained model families. Compare shared-space alignment against direct pairwise mappings.

### B. Platonic Graft Neurons — PLATOGRAFT

Develop an experimental graft neuron that translates and distributes internal representations between heterogeneous neural regions.

Each graft should optionally contain:

- Input representation encoder and alignment transformation.
- Confidence estimator, relevance detector, signal normaliser and gating mechanism.
- Direct projection pathway and local pulse-wave distribution pathway.
- Recurrent feedback pathway and local plasticity controller.
- Output representation decoder.

Support both direct parallel latent projection to destination neurons and controlled spatial or graph-based pulse propagation through nearby neurons.

Investigate whether combining both pathways improves signal fidelity, information distribution, robustness, learning efficiency, memory retrieval, coordination between neural regions and computational cost.

Pulse-wave propagation must be bounded and numerically stable. Prevent uncontrolled amplification, oscillation and signal duplication. Compare against conventional dense adapters, attention, linear transformations and standard model-stitching layers.

### C. Forward-Only Learning Engine — DUSTCORE

Implement the original Q Labs Dust method and experimentally extend it to heterogeneous recurrent connectomes.

For a linear neural operation:

`h = Wx + b`

Introduce activation perturbations:

`h̃ = h + σϵ`

Where the perturbation vector is sampled from a specified distribution. Measure the effect on the objective and construct an estimated local error signal from reward-weighted perturbations.

For a simple experimental baseline:

`δ̂ = E[(L_perturbed − L_clean) × ϵ] / σ`

Estimate the corresponding local weight gradient:

`ĝ_W = E[δ̂ xᵀ]`

Apply an optimiser using the estimated gradient. This simple estimator is not a substitute for reproducing the full Dust algorithm and its credit-assignment rules. Preserve per-example correlations when computing outer products; explicitly test the assumptions behind the estimator.

Implement distinct optimisation modes:

- Conventional backpropagation baseline.
- Faithful Dust reference.
- Node perturbation baseline.
- Parameter perturbation baseline.
- Dust with variance reduction.
- Dust with adaptive perturbation scales.
- Dust with local plasticity.
- Dust with structural adaptation.
- Hybrid Dust and selective backpropagation.
- Strictly backpropagation-free student training.

In strict forward-only mode:

- Disable autograd.
- Do not invoke backward passes or calculate exact gradients through the student network.
- Do not secretly train adapters using backpropagation.
- Permit closed-form alignment calculations, local manually calculated updates and estimated-gradient optimisers.
- Audit all parameter mutations.

Teacher models may have been pretrained using backpropagation. Clearly distinguish this from whether PROMETHEAN itself uses backpropagation during training. Report these as separate claims.

Investigate activation perturbations for dense neurons, recurrent neurons, synthetic graft neurons, dual-soma neurons, dendritic compartments, spiking units, routing gates, memory controllers and non-differentiable operations.

Treat recurrent and non-differentiable extensions as experimental, not previously validated Dust capabilities.

### D. Dynamic Connectome Engine — MORPHOCORE

Represent the computational architecture as a typed, directed neural graph.

Support:

- Excitatory and inhibitory connections, heterogeneous neuron types and dense computational clusters.
- Sparse neural pathways, recurrent neural circuits and delayed connections.
- Neuromodulatory signals, plastic synapses and frozen knowledge regions.
- Specialist subnetworks, graft neurons, memory regions, predictive regions and executive control regions.

Each neuron or computational region must expose its input and output contracts, activation state, trainable parameters, plasticity rules and resource usage.

Implement a combination of sparse graph operations and vectorised tensor computation. Do not execute millions of individual Python neuron objects when batched operations can be used.

Support controlled neurogenesis, synaptogenesis, axonal growth, dendritic expansion, neuron duplication, specialist splitting, specialist merging, structural pruning, regeneration and topology rollback.

Introduce new neurons when persistent residual error, novel input patterns or specialist saturation justify expansion. Require new structures to demonstrate measurable benefit before permanent retention.

Perform structural changes between stable training intervals, not arbitrarily during active tensor computation.

### E. Local Biological Adaptation — NEUROPLASTIC

Implement optional Hebbian learning, Oja's rule, BCM learning, spike-timing-dependent plasticity, reward-modulated Hebbian learning, eligibility traces, homeostatic scaling, synaptic consolidation, activity-dependent decay and neuromodulatory gating.

Example experimental local learning rule:

`Δw_ij = η × M(t) × e_ij(t) − λw_ij`

Where `M(t)` is a bounded modulatory signal, `e_ij(t)` is a local eligibility trace, `η` is the learning rate and `λ` controls decay.

Investigate dopamine-inspired reward prediction signals, novelty signals and uncertainty-dependent plasticity. These are computational abstractions, not validated biological brain simulations.

Avoid conflicting simultaneous optimisation rules. Allow region-specific learning policies and explicit scheduling. Implement continual learning with bounded changes, drift monitoring and rollback.

### F. Representation-Aware Neural Pruning — PLATOPRUNE

Develop a pruning algorithm that evaluates the semantic and functional importance of neurons, connections and computational regions. Do not rely exclusively on weight magnitude.

Construct an experimental importance measure using task-loss sensitivity, causal intervention impact, representation distortion, alignment degradation, activation frequency, information redundancy, memory retention, structural connectivity and computational cost.

Use held-out validation data to verify pruning decisions without leaking final test data into training.

Compare magnitude pruning, random pruning, activation-based pruning, structured pruning, representation-aware pruning and hybrid Dust-guided pruning.

After pruning:

1. Recalculate graph connectivity.
2. Validate structural invariants.
3. Re-evaluate representation alignment.
4. Recover performance through distillation or forward-only optimisation.
5. Reject changes that exceed predefined degradation thresholds.

Optimise actual exported model size and measured execution cost, not simply sparsity percentages.

### G. Knowledge Transplantation and Distillation — KNOWLEDGECORE

Build a teacher-to-student knowledge-transfer system that uses both SUPERMIX and SONAPSE evidence banks.

Support output-logit distillation, soft-target distillation, intermediate representation distillation, Platonic aligned feature distillation, behaviour cloning, trajectory distillation, world-model distillation, multi-teacher distillation, specialist knowledge transplantation, self-distillation, failure-guided replay and confidence-weighted teacher selection.

Define a configurable composite objective:

`L_total = αL_task + βL_distill + γL_align + δL_memory + εL_world + ζL_resource`

Choose appropriate objectives per task and normalise their scales. Where relevant, use teacher disagreement to identify uncertain or contradictory examples. Do not blindly reinforce incorrect teacher outputs.

Distinguish temporary latent-state injection, persistent knowledge transfer, ordinary distillation, external retrieval, memorisation and genuine generalisation.

After knowledge transplantation, remove the donor model and test whether the recipient retains the acquired capability. A model that still requires external teacher inference is not a standalone distilled model.

### H. Recursive Cognition — RECURSIONCORE

Reuse validated concepts from SONAPSE-RECURSION.

Implement bounded recursive computational regions capable of repeatedly processing internal states.

Support recurrent reasoning, iterative prediction refinement, internal simulation, error correction, dynamic computation depth, adaptive halting, hierarchical temporal abstraction and internal working memory.

Investigate training recurrent computation through backpropagation through time as a baseline, forward-only perturbation, temporal eligibility traces, local prediction objectives and reward-weighted temporal credit assignment.

Enforce strict limits on recursion depth, memory, processing time and numerical instability. Compare against simpler fixed-depth architectures.

### I. Computational Imagination — ONEIRICCORE

Investigate concepts from SONAPSE-ONEIRIS and related world-model projects.

Create an internal latent simulation subsystem that can reconstruct previously observed states, predict future states, generate alternative trajectories, combine compatible memory representations, evaluate candidate actions, replay useful experiences and detect discrepancies between predictions and observations.

Begin with deterministic and stochastic lightweight environments: gridworld navigation, object interaction, partially observable environments, resource collection, predator-prey simulations and simple physics-based environments.

Measure whether internal simulation improves planning and sample efficiency relative to agents without imagination. Do not equate internal simulation with consciousness or subjective experience.

---

## 6. Multimodal intelligence architecture

Design the system so that different modalities can communicate through aligned internal representations.

Potential modalities include text, mathematical expressions, images, audio, video, motion, 3D geometry, environmental state, agent actions, spatial memory and time-series data.

The initial implemented model must focus on a manageable subset. Prioritise:

1. Text and symbolic reasoning.
2. Visual recognition.
3. Environmental prediction and control.

Introduce a controlled shared representation space with modality-specific encoders and output decoders. Test whether knowledge learned in one modality improves another.

Example experiment:

- An image encoder learns object representations.
- A language module learns corresponding object descriptions.
- An environment agent learns object interactions.
- PLATOSPACE aligns paired representations.
- PLATOGRAFT transfers information between regions.
- DUSTCORE adapts the recipient.
- Distillation consolidates useful representations into the standalone model.

Do not claim successful multimodal intelligence simply because several encoders connect to a shared vector. Require measurable cross-modal transfer on held-out tasks.

---

## 7. Model size hierarchy

Design the architecture to scale through multiple deployment profiles.

| Model | Target exported size |
|---|---:|
| PROMETHEAN Seed | Below 1 MB where feasible |
| PROMETHEAN Nano | 1–5 MB |
| PROMETHEAN Micro | 10–50 MB |
| PROMETHEAN Lite | 50–250 MB |
| PROMETHEAN Core | 250 MB–1 GB |
| PROMETHEAN Lab | Configurable |

Prioritise functional Seed and Nano prototypes first.

For the Nano model, investigate INT8 weights, INT4 weights, mixed-precision storage, low-rank matrices, sparse graph representations, shared weight dictionaries, parameter tying, compressed alignment matrices, quantised memory representations, compact tokenisation and small specialist decoders.

A 5 MB INT8 model can theoretically contain approximately five million one-byte parameters before metadata, topology, tokenizer and other overheads. Therefore, measure the entire deployable model artifact.

Report separately: weight storage, alignment matrices, graph topology, tokenizer, persistent memory, quantisation metadata, runtime dependencies, peak working RAM and total exported size.

Do not hide required model weights in external downloads or runtime code to satisfy the size target. The 1–5 MB target is a research constraint, not a promise of general-purpose LLM capabilities.

---

## 8. Training pipeline

Implement a staged, resumable training pipeline.

### Stage 0 — Evidence discovery

Inspect the central research banks, discover compatible checkpoints, identify replicated findings, establish resource budgets, freeze evaluation sets, record source commits and define experimental hypotheses.

### Stage 1 — Reference reproductions

Reproduce a small Q Labs Dust experiment, reproduce Plato's Key-style hidden-state transplantation, validate local plasticity implementations and establish conventional backpropagation baselines.

Where original-scale replication exceeds hardware capabilities, produce a clearly labelled reduced-scale reproduction.

### Stage 2 — Independent specialist preparation

Load or train small independent specialist networks, construct paired anchor datasets, extract internal activations, measure compatibility and establish independent specialist performance.

### Stage 3 — Platonic alignment

Fit closed-form transformations, select compatible layers using validation data, perform causal hidden-state swaps, evaluate unseen concepts and measure alignment robustness.

### Stage 4 — Connectome integration

Construct a heterogeneous computational graph, insert validated specialists, introduce graft neurons, validate signal routing and test combined inference.

### Stage 5 — Forward-only training

Train recipient regions through activation perturbations, optimise routing and graft communication, track estimator variance, compare performance against backpropagation and record actual computational costs.

### Stage 6 — Structural adaptation

Introduce controlled neurogenesis and sparse connectivity, test structural plasticity, prune redundant pathways and reject harmful mutations.

### Stage 7 — Continual learning

Introduce sequential tasks, measure catastrophic forgetting, test constrained replay, investigate memory consolidation and compare against established continual-learning baselines.

### Stage 8 — Multimodal distillation

Distil knowledge from compatible specialists, consolidate internal representations, remove redundant donor networks and fine-tune using selected forward-only or hybrid methods.

### Stage 9 — Compression

Apply representation-aware pruning, quantise compatible components, compress alignment transformations, export standalone deployment artifacts and measure performance degradation.

### Stage 10 — Final evaluation

Run frozen test sets, perform complete ablation studies, replicate positive findings, generate research reports and register evidence using existing infrastructure.

Do not advance through experimental gates merely because a training process completed.

---

## 9. Experimental programme

Implement the following comparisons.

| ID | Architecture | Learning |
|---|---|---|
| A | Standard fixed network | Backpropagation |
| B | Same fixed network | Dust |
| C | Same fixed network | Local plasticity |
| D | Heterogeneous fixed network | Ordinary learned adapters |
| E | Heterogeneous fixed network | Plato's Key alignment |
| F | Heterogeneous fixed network | Alignment + Dust |
| G | Adaptive connectome | Alignment + Dust + plasticity |
| H | Adaptive connectome | Alignment + Dust + plasticity + growth |
| I | Adaptive connectome | Full PROMETHEAN |
| J | Adaptive connectome | Full PROMETHEAN with hybrid backpropagation |

Use nested comparisons so individual component effects can be isolated.

Required ablations:

- Remove Platonic alignment; replace alignment with random orthogonal mappings or learned linear adapters; shuffle paired anchor correspondence.
- Remove graft neurons and pulse propagation independently.
- Remove Dust and local plasticity independently.
- Disable neurogenesis and structural pruning independently.
- Disable replay, recursive cognition, imagination and distillation independently.
- Disable central-bank checkpoint reuse.
- Replace specialised regions with parameter-matched conventional networks.

For small experiments, target at least five independent random seeds, subject to available computation. Report actual completed seeds. Use predefined hypotheses and promotion criteria. Include failed and negative results.

---

## 10. Research metrics

### Intelligence and task performance

Accuracy, validation loss, cross-entropy, perplexity where appropriate, F1 score, agent success rate, cumulative reward, generalisation to unseen states and out-of-distribution performance.

### Representation transfer

Self-swap performance, cross-model transplantation accuracy, random-swap baseline, representation reconstruction error, cosine similarity, mutual nearest-neighbour agreement, held-out concept transfer, cross-modal intervention success and knowledge retention after donor removal.

### Learning efficiency

Samples consumed, tokens consumed, forward evaluations, backward evaluations, estimated FLOPs, wall-clock training time, peak memory, gradient-estimator variance and convergence stability.

### Structural efficiency

Active parameter count, total parameter count, neuron count, synapse count, graph sparsity, model artifact size, inference latency, recursion depth and structural mutation acceptance rate.

### Continual learning

Average accuracy, forward transfer, backward transfer, forgetting, replay dependence, representation drift and recovery after structural damage.

Compare algorithms under separate matched-data, matched-compute, matched-parameter and matched-wall-clock protocols. Do not treat these different constraints as interchangeable.

Do not claim energy-efficiency improvements unless energy consumption is actually measured or a clearly labelled proxy is used.

---

## 11. Research dashboard

Develop a complete local research interface that allows the architecture to be inspected and controlled.

Include:

- Interactive 2D or 3D connectome visualisation, neural-region activity and live activation signals.
- Graft-neuron signal paths and pulse-wave propagation.
- Representation alignment visualisation and PCA projections.
- Learning curves, memory utilisation, neuron growth and pruning events, and distillation progress.
- Experiment comparison, ablation comparison, checkpoint management and evidence-bank browsing.
- Training controls, model export and reproducible experiment replay.

Allow switching between conventional backpropagation, Dust, local plasticity, Platonic alignment, hybrid modes and full PROMETHEAN.

Include an interactive causal intervention laboratory where researchers can disable neural regions, replace hidden states, inject aligned representations, alter routing, modify a graft, remove a connection, measure causal performance changes and restore the original state.

Clearly distinguish simulated visualisations from real training measurements. Provide a lightweight browser-based interface and keep the actual training engine independent of the UI.

---

## 12. Repository architecture

Create a new repository or local project named `SONAPSE-SUPERMIX-PROMETHEAN`.

Suggested structure:

```text
SONAPSE-SUPERMIX-PROMETHEAN/
    README.md
    pyproject.toml
    LICENSE
    configs/
    research/
    src/
        promethean/
            core/
            connectome/
            neurons/
            alignment/
            platograft/
            dust/
            plasticity/
            morphogenesis/
            pruning/
            distillation/
            recursion/
            imagination/
            multimodal/
            memory/
            routing/
            compression/
            evidence/
            evaluation/
            serialization/
            runtime/
    adapters/
        sonapse/
        supermix/
        nexus/
    experiments/
        reference/
        alignment/
        dust/
        transplantation/
        continual/
        multimodal/
        compression/
        ablations/
    datasets/
        manifests/
    checkpoints/
    evidence/
    benchmarks/
    dashboard/
    tests/
    scripts/
    reports/
    docs/
```

Adapt this structure to reuse existing shared modules where practical. Avoid duplicating infrastructure already implemented in central repositories.

Implement configuration validation, deterministic seeding, structured logging, checkpointing, resume support, atomic artifact writes, schema versioning, dependency pinning, artifact integrity checks, dataset provenance, safe model loading, explicit training budgets and automated tests.

Never load untrusted executable checkpoints without inspection and safeguards. Prefer safe tensor formats and validated structured metadata.

---

## 13. Hardware and computational constraints

The development environment may have limited CPU, RAM and disk resources. Build CPU-first.

Support optional CUDA, DirectML where compatible, ONNX Runtime, WebGPU inference and WASM inference, and quantised deployment.

Detect available hardware rather than assuming access to a powerful GPU.

Implement small pilot configurations, bounded training batches, cached teacher representations, incremental artifact loading, disk-aware checkpoint retention, resume after interruption, maximum wall-clock budgets, memory limits, cancellation support and resource monitoring.

Reuse the existing campaign safety controls. Do not remove existing evidence or checkpoints to free space without explicit authorisation. Avoid repeatedly downloading equivalent artifacts.

Use reduced-scale experiments to reject weak hypotheses before expensive training. Prioritise completed, reproducible scientific results over large numbers of unfinished experiments.

---

## 14. Required automated tests

Implement tests for:

- Orthogonal alignment recovery on synthetic data, scale recovery, different representation dimensions and rank-deficient alignment.
- Held-out anchor separation, hidden-state swap correctness and alignment cache invalidation.
- Dust gradient-estimator behaviour, gradient-estimator agreement on small differentiable networks and strict forward-only training.
- Frozen teacher integrity and local plasticity stability.
- Graph mutation validity, graph serialization, neurogenesis rollback and synaptic pruning.
- Recurrent numerical stability, recursion termination and replay determinism.
- Distillation correctness, quantisation error, exported model size and standalone inference.
- Checkpoint recovery, data leakage detection and evidence registration.

For gradient-estimator validation, exact gradients may be calculated in a separate diagnostic test. They must not influence strict forward-only training updates.

Ensure that a complete smoke experiment can run on an ordinary CPU.

---

## 15. Scientific originality investigation

Investigate the following candidate contributions.

### H1 — Platonic grafting

Closed-form representation alignment combined with synthetic graft neurons improves communication between independently trained heterogeneous neural regions.

### H2 — Forward-only structural learning

Activation perturbation optimisation enables dynamic connectomes to learn effectively despite containing unconventional or non-differentiable operations.

### H3 — Alignment-guided neurogenesis

New neural regions can initialise themselves from compatible specialist representations rather than beginning with entirely random knowledge.

### H4 — Semantic structural pruning

Representation-aware pruning preserves transferable information better than magnitude pruning under comparable deployment budgets.

### H5 — Persistent latent knowledge transplantation

Information initially transferred through hidden-state transplantation can be consolidated into a recipient's parameters and retained after the donor is removed.

### H6 — Multimodal representation circulation

Aligned neural regions can exchange task-relevant information across modalities without mandatory conversion into text.

### H7 — Adaptive hybrid learning

Combining intermittent global forward-only optimisation with continuous local plasticity improves continual learning under comparable resource budgets.

### H8 — Recursive knowledge consolidation

Internal simulation and replay can produce useful training experiences that improve external task performance.

### H9 — Compressed heterogeneous intelligence

A compact standalone student can retain selected capabilities from multiple heterogeneous teacher networks within a substantially smaller model artifact.

### H10 — Self-repairing neural architecture

A damaged computational graph can recover useful functionality through local adaptation, forward-only optimisation and controlled structural regeneration.

For every hypothesis, specify the null hypothesis, experimental method, baselines, independent variables, dependent variables, confounding factors, success thresholds, computational cost, replication requirements and conditions that would falsify the hypothesis.

Do not assume that all hypotheses will succeed.

---

## 16. Optional experimental extension — Universal Neural Exchange Protocol

Investigate a standard interface allowing trained SONAPSE and SUPERMIX models to exchange internal representations. Extend SONAPSE-SCX where appropriate.

Support metadata describing representation dimension, modality, source model, source layer, token position or temporal context, normalisation statistics, representation version, alignment identifier, confidence and computational requirements.

Develop compatibility checks and conversion adapters. Investigate whether this interface enables an evolving ecosystem of independently trained specialist models that can communicate through learned or closed-form latent bridges.

Do not assume universal compatibility.

---

## 17. Research reporting and central-bank integration

At the end of every meaningful experimental phase, generate experiment configurations, source commit references, dataset manifests, training logs, evaluation results, checkpoint hashes, resource measurements, failure reports, statistical summaries, ablation results and replication instructions.

Register compatible results with the existing SONAPSE and SUPERMIX evidence banks through their supported interfaces. Maintain provenance for all imported and generated artifacts.

Produce the following documents:

- `RESEARCH_AUDIT.md`
- `ARCHITECTURE.md`
- `PRIOR_ART.md`
- `HYPOTHESES.md`
- `DUST_REPRODUCTION.md`
- `PLATOS_KEY_REPRODUCTION.md`
- `EVIDENCE_COMPATIBILITY_MATRIX.md`
- `TRAINING_REPORT.md`
- `ABLATION_REPORT.md`
- `COMPRESSION_REPORT.md`
- `MODEL_CARD.md`
- `SCIENTIFIC_LIMITATIONS.md`
- `NEGATIVE_RESULTS.md`
- `REPRODUCIBILITY.md`
- `FUTURE_RESEARCH.md`

Also create a publication-style research manuscript if the experimental results justify it.

Suggested title: **PROMETHEAN: Forward-Only Optimisation and Platonic Representation Transplantation in Self-Reorganising Heterogeneous Neural Connectomes**.

Do not publish claims of state-of-the-art performance without direct, fair and reproducible comparisons.

---

## 18. Minimum viable scientific deliverable

Before attempting a large general-purpose model, produce a small but complete experiment demonstrating the following:

1. Independently trained donor and recipient neural regions.
2. Closed-form representation alignment fitted on separate anchor data.
3. Successful or unsuccessful held-out causal representation transfer, reported accurately.
4. A working synthetic graft connecting compatible regions.
5. Forward-only recipient training using Dust or a clearly identified extension.
6. Controlled structural growth and pruning.
7. Distillation into a standalone student.
8. Evaluation after the donor models are removed.
9. Comparison against conventional parameter-matched baselines.
10. Export of a working compact model.
11. Complete reproducibility artifacts.

If the full system underperforms simpler baselines, identify why and reduce complexity. Do not continue adding mechanisms simply because they appear innovative.

---

## 19. Definition of completion

The project is not complete when the repository structure, interface or documentation has been created. Completion requires actual execution of the relevant experiments.

Deliver:

- Runnable source code, working training engine and working inference engine.
- Reference research implementations and integrated evidence-bank adapters.
- At least one trained experimental checkpoint and a standalone compact model where feasible.
- Automated test results, real benchmark outputs and ablation studies.
- Research dashboard and reproducibility instructions.
- Honest scientific conclusions and a prioritised list of unresolved experiments.

Provide exact commands for installation, training, evaluation, export and dashboard execution.

Do not fabricate datasets, performance figures, experimental findings or successful test logs. Do not claim that an experiment was executed unless it actually ran.

If blocked by hardware, missing artifacts or incompatible dependencies, document the blocker and complete the remaining feasible work.

---

## 20. Final execution instructions

Begin by inspecting the existing workspace and research repositories.

Then:

1. Audit all relevant central-bank evidence.
2. Inspect the primary Q Labs and Stanford research.
3. Establish the prior-art landscape.
4. Produce the architecture and experiment plan.
5. Implement and test the reference methods.
6. Construct the minimum viable PROMETHEAN model.
7. Execute CPU-compatible experiments.
8. Evaluate competing architectures.
9. Integrate experimentally justified structural adaptation.
10. Distil and compress the model.
11. Export and test standalone inference.
12. Register reproducible findings with the existing research infrastructure.
13. Generate the final scientific report.

Do not stop at planning or scaffolding. Do not rebuild the research banks. Do not replace existing repositories, frozen benchmarks or checkpoints.

Work incrementally, preserving validated functionality. Use available computational resources intelligently and prioritise experiments with the greatest scientific information value. Keep strict forward-only and hybrid training results separate. Do not force a positive conclusion.

The ultimate goal is not merely to build another AI model. It is to determine whether a new computational paradigm can emerge from combining latent representation transplantation, forward-only optimisation, biologically inspired local learning, dynamic neural structure and knowledge consolidation.

**Begin implementation.**
