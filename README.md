# NeuroCircuit-AI

NeuroCircuit-AI is a reproducible research platform for testing how controlled circuit-level changes affect attention and working memory in a biologically constrained recurrent neural network. Version 0.2 adds a publication-oriented layer: delay generalization, matched and structured controls, combined perturbations, gated architecture baselines, calibration, network-connectivity measurements, seed-level statistics, evidence provenance, checksum-tracked artifacts, and automatic research reports.

This is a computational hypothesis-testing tool. It does **not** model a person or an entire psychiatric diagnosis, accept patient data, diagnose schizophrenia, recommend treatment, or predict medication response.

## What is implemented

- Synthetic delayed match-to-sample trials with fixation, cue, delay, distractor, second delay, and probe periods.
- A continuous-time rate RNN with an 80/20 excitatory/inhibitory split and structural Dale-style outgoing sign constraints.
- Healthy-only training with frozen post-training checkpoints and held-out deterministic evaluation trials.
- Seven perturbation and control families: inhibition, matched random-population scaling, global and structured disconnection, internal noise, recurrent gain, and combined inhibition-plus-noise.
- Zero-severity equivalence, monotonic parameter-severity, task-label, period-boundary, sign-constraint, and training smoke tests.
- Accuracy, calibration, distractor cost, response variance, E/I activity, state drift, linear decoding, cue separation, hidden-state connectivity, dimensionality, autocorrelation, and spectral stability.
- Multi-delay generalization and optional GRU/LSTM behavioral comparators.
- Bootstrap trial-level intervals plus network-seed summaries, paired effects, Holm correction, effect sizes, and factorial interaction tests.
- Mechanism-matched bounded rescue curves and a recovery index.
- Failure-safe registries containing the frozen config, environment, checkpoints, history, metrics, statistics, checksums, and generated report.
- A Streamlit explorer that reads saved results; the dashboard does not silently retrain models.

## Architecture

```text
synthetic task -> healthy E/I RNN -> frozen checkpoint
                                      |
                       controlled perturbation sweep
                                      |
                    behavior + hidden-state analysis
                                      |
                       bounded mechanism rescue
                                      |
                    versioned registry -> dashboard
```

The implementation is under `src/neurocircuit_ai/`:

- `task.py`: trial generation and event metadata
- `model.py`: continuous-time E/I rate dynamics
- `perturbations.py`: parameterized perturbation and rescue operators
- `training.py`: healthy-model fitting and checkpoint selection
- `analysis.py`: behavioral and internal-state measurements
- `experiment.py`: repeated-seed orchestration
- `registry.py`: reproducible artifacts
- `dashboard.py`: read-only result exploration
- `statistics.py`: network-level aggregation, paired effects, multiplicity correction, and interaction tests
- `reporting.py`: automatic evidence-bounded research reports

Research documentation:

- `docs/RESEARCH_PROTOCOL.md`: preregistered-style hypotheses and analysis plan
- `docs/METHODS.md`: task, model, perturbation, metric, and statistical definitions
- `docs/ETHICS_AND_GOVERNANCE.md`: prohibited claims and human-data safeguards
- `docs/EMPIRICAL_DATA_EXTENSION.md`: gated future COBRE/fMRI comparison
- `references/evidence_sources.yaml`: page-level mapping to the supplied papers

## Setup on Windows PowerShell

Python 3.11–3.13 is required. From this repository:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

If `py -3.13` is unavailable, substitute another installed Python between 3.11 and 3.13.

## Run the quick experiment

```powershell
.\.venv\Scripts\neurocircuit.exe validate-config --config configs\quickstart.yaml
.\.venv\Scripts\neurocircuit.exe run --config configs\quickstart.yaml
```

The quick configuration is intended to verify the complete workflow on a laptop. It uses one seed and a small model, so it is not suitable for scientific conclusions. Use `configs/pilot.yaml` for a three-seed end-to-end pilot of statistics and baselines. The confirmatory ten-seed design is in `configs/research.yaml` and is intentionally not launched automatically because it is a substantial compute job.

```powershell
.\.venv\Scripts\neurocircuit.exe run --config configs\pilot.yaml
.\.venv\Scripts\neurocircuit.exe run --config configs\research.yaml
```

## Explore saved results

```powershell
.\.venv\Scripts\neurocircuit.exe dashboard --outputs outputs
```

The dashboard includes assumptions, healthy and baseline curves, delay generalization, perturbation sweeps, internal dynamics, rescue, seed-level statistics, evidence provenance, the frozen configuration, and exports.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
```

## Perturbation semantics

All public severities use a normalized `[0, 1]` scale. Zero must reproduce the reference circuit exactly.

| Perturbation | Severity mapping at 1.0 | Intended computational interpretation |
|---|---:|---|
| Reduced inhibition | 50% reduction of inhibitory outgoing magnitude | Weaker modeled distractor suppression / altered E-I balance |
| Random population scaling | Same number of randomly selected presynaptic populations scaled | Matched population/parameter control |
| Recurrent disconnection | 40% deterministic masking of off-diagonal connections | Reduced effective recurrent connectivity |
| Excitatory disconnection | 40% deterministic masking within E-to-E connectivity | Structured dysconnection control |
| Neural noise | Gaussian drive noise with sigma 0.5 | Increased trial-to-trial state instability |
| Reduced gain | 50% global recurrent scaling | Generic recurrent-gain control |
| Combined inhibition and noise | Both mappings at the same severity | Factorial interaction hypothesis |

The biological description is deliberately secondary to the exact computational operation. These manipulations are not claims about neurotransmitter concentration, human neural connectivity, or disease causation.

## Reproducibility contract

Training, validation, and evaluation use distinct deterministic seed offsets. The selected healthy state is frozen before perturbation. Each registry captures the configuration hash, model checkpoint metadata, seed-level learning history, and long-format outcomes. Main findings should be evaluated with `configs/research.yaml`, independent networks as replication units, uncertainty intervals, and prespecified statistical comparisons.
