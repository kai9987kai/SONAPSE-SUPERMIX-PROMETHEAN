# SONAPSE-SUPERMIX PROMETHEAN (PROMETHEAN-full)

![PROMETHEAN overview](docs/promethean_overview.webp)

PROMETHEAN tests whether independently trained neural regions can exchange internal representations (closed-form Plato's Key style alignment), learn without backpropagation (Q Labs Dust, reduced scale), restructure themselves (growth and pruning), and consolidate into a small standalone model. It is a self-contained project built from [`PROMPT.md`](PROMPT.md). It does not import from the frozen MVP in `../SONAPSE-SUPERMIX-PROMETHEAN/`.

Everything runs on CPU in NumPy. All results come from real runs on scikit-learn's bundled 8×8 `digits` dataset (plus small generated tasks such as gridworlds and symbolic strings), so they are research-scale findings, not general capability. Teacher regions are pretrained with backprop; whether PROMETHEAN's *own* training uses backprop is reported separately for every result.

## Install
```
pip install -e .[test]          # numpy, scikit-learn, scipy, pytest
pip install -e .[central]       # optional: torch + h5py, only for the read-only SUPERMIX / SONAPSE adapters
```
`requirements-lock.txt` pins the versions used for the recorded runs.

## Test
```
python -m pytest -q             # 47 tests
```

## Train and evaluate (staged, resumable pipeline, PROMPT §8)
```
python scripts/pipeline.py --list            # every stage and experiment
python scripts/pipeline.py --stages 0-10     # run or resume (completed stages with an unchanged config are skipped)
python scripts/pipeline.py --stages 6 --force
python scripts/pipeline.py --smoke           # 1-seed CPU smoke test of every stage
python experiments/reference/mvp_digits.py --seeds 5 --optimizer dust   # any single experiment
```
Each experiment writes `evidence/<name>_results.json`, containing per-seed numbers, means, 95% CIs and paired differences. State and logs go to `reports/pipeline_state.json` and `reports/pipeline_log.jsonl`.

## Export and standalone inference
Experiments export int8 models to `checkpoints/*.npz`. Live-training saves go to `checkpoints/live/`, as float32 for continuing plus `_int8.npz` for deployment. `src/promethean/compression/export.py` also provides int4 and low-rank `export_compact`. Exported models load with `allow_pickle=False` and run with plain NumPy (`load_int8` + `infer`).

## Dashboard, live inference and live training
```
python scripts/build_dashboard_data.py   # rebuild dashboard/data.json from real artifacts
python dashboard/server.py               # http://127.0.0.1:8770/   (optional: python dashboard/server.py 8772)
```
The server only listens on 127.0.0.1. It refuses to start if the port is already in use. All three pages show measured data; nothing in the UI is simulated.

| Page | What it does |
|---|---|
| `/` research dashboard | Experiments and ablations with CIs and paired differences. A connectome view: activations measured on test images, layout computed from the graph (longest-path depth). Alignment PCA, Dust vs backprop learning curves, a causal-intervention lab (silence, scale or add noise to units on real weights), and commands. |
| `/live.html` live inference | Draw a digit, load a frozen-test image, or stream the test set with running accuracy, through any exported checkpoint. Shows probabilities, hidden activations and latency. Newly saved live models appear automatically. |
| `/train.html` live training | **Continues training from the latest finished model** (newest `checkpoints/live/*.npz`, else the newest exported checkpoint). Start or pause; switch between Dust reference, node perturbation and backprop. Grow or prune hidden units between intervals; prune scores are computed on validation data. The page shows a live learning curve, 24 live validation examples, hidden activations and weight norms, and an event log. You can draw on the model while it trains. **Save** scores the frozen test split once (float and int8), writes a provenance JSON, and makes the result the new latest model. A badge shows whether the session stayed strictly forward-only (0 backward passes). |

Engine and UI are separate. All training happens in `src/promethean/runtime/live.py`; the server only drives it. Updates use the train split, the curve and examples use validation, and the test split is touched only on save.

## Layout (PROMPT §12)
```
src/promethean/
  core/            MLP regions, losses; backprop BASELINE only
  dust/            reference.py (faithful reduced-scale Dust), nodepert.py (baseline)
  alignment/       Procrustes (published full-width + PCA variants), shared space/GPA, RSA, mutual-kNN
  platograft/      graft: map -> gate -> bounded pulse diffusion
  plasticity/      Hebb, Oja, BCM, STDP, three-factor eligibility rule, homeostatic scaling
  connectome/      typed region graph (E/I, delays, frozen regions), validation, rollback, npz+json
  morphogenesis/   growth, unit removal, pruning criteria
  pruning/         PLATOPRUNE composite importance + accept/reject degradation gate
  neurons/         LIF spiking layer, dual-soma layer, step/sign units, neuron contracts
  memory/          bounded reservoir replay (per-class quota, failure-prioritised, serialisable)
  routing/         hard top-k mixture-of-experts router
  multimodal/      symbolic-text modality encoder
  distillation/    KNOWLEDGECORE composite loss, teacher consensus / label gate
  recursion/       RECURSIONCORE bounded recurrent region
  imagination/     ONEIRICCORE gridworld + Dyna-style imagination
  compression/     int8 / int4 / low-rank export and loaders
  serialization/   UNEP representation-exchange packets (§16)
  evaluation/      frozen digits splits and metrics
  evidence/        summaries, paired CIs, NEXUS manifests and local registration
  runtime/         atomic writes, logs, budgets, config validation, live.py (live training)
adapters/          supermix/ (Tether donor banks), sonapse/ (NEXUS .npz/.scx reader), nexus/ (registration)
experiments/       reference, alignment, dust, transplantation, continual, multimodal, compression, ablations
configs/ evidence/ checkpoints/ reports/ dashboard/ docs/ tests/ scripts/
```

## Central research banks
- Results register into the existing NEXUS store (`C:\Users\kai99\Desktop\kjk`) under `project_id = PROMETHEAN-full`, local only: `python scripts/register.py evidence/<file>.json`. Nothing is synced or uploaded.
- `adapters/supermix/tether_donors.py` loads SUPERMIX-Tether donor banks read-only (`torch.load(weights_only=True)`).
- `adapters/sonapse/checkpoints.py` reads the SONAPSE checkpoint store read-only: dense connectomes, CSR weights and `.scx` HDF5. It refuses pickled arrays.
- `experiments/transplantation/sonapse_reservoir.py` reuses the 7 SONAPSE connectomes as fixed recurrent regions. Over 5 seeds they beat shuffled and random recurrence (+0.012 in 5 of 5 seeds), but are no better than having no recurrence (+0.0006).

## Documents (PROMPT §17)
All 15 required documents are in `docs/` and were written from the evidence files, including negative results:
[ARCHITECTURE](docs/ARCHITECTURE.md), [RESEARCH_AUDIT](docs/RESEARCH_AUDIT.md), [PRIOR_ART](docs/PRIOR_ART.md), [HYPOTHESES](docs/HYPOTHESES.md), [DUST_REPRODUCTION](docs/DUST_REPRODUCTION.md), [PLATOS_KEY_REPRODUCTION](docs/PLATOS_KEY_REPRODUCTION.md), [EVIDENCE_COMPATIBILITY_MATRIX](docs/EVIDENCE_COMPATIBILITY_MATRIX.md), [TRAINING_REPORT](docs/TRAINING_REPORT.md), [ABLATION_REPORT](docs/ABLATION_REPORT.md), [COMPRESSION_REPORT](docs/COMPRESSION_REPORT.md), [MODEL_CARD](docs/MODEL_CARD.md), [SCIENTIFIC_LIMITATIONS](docs/SCIENTIFIC_LIMITATIONS.md), [NEGATIVE_RESULTS](docs/NEGATIVE_RESULTS.md), [REPRODUCIBILITY](docs/REPRODUCIBILITY.md), [FUTURE_RESEARCH](docs/FUTURE_RESEARCH.md).

## Not implemented
The optional §13 back-ends (CUDA, DirectML, ONNX Runtime, WebGPU, WASM) are not implemented; everything is CPU NumPy. The original-scale Dust language-model results and Plato's Key LLM-scale transplantation are out of reach on this hardware. Only clearly labelled reduced-scale reproductions exist.
