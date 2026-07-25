# NeuroCircuit-AI Advanced Research Protocol

## Research objective

Test whether distinct, precisely specified changes to a trained excitatory-inhibitory recurrent circuit produce dissociable behavioral and dynamical failures during delayed match-to-sample performance, and whether bounded mechanism-matched compensation reverses those failures.

The project models a narrow computation. It does not model a person, the full biology of schizophrenia, diagnosis, prognosis, medication response, or treatment suitability.

## Evidence basis

The supplied Brain Sciences viewpoint motivates working-memory challenge conditions and network-level dysconnectivity measurements. The supplied Diagnostics review motivates explainability, external validation, uncertainty, reproducibility, data governance, and careful multimodal extension. The exact evidence-to-feature mapping is stored in `references/evidence_sources.yaml`.

Neither paper provides direct validation for this synthetic circuit model. Their role is to motivate scientifically useful measurements and safeguards.

## Confirmatory hypotheses

1. The healthy E/I network will exceed 90% held-out accuracy at its training delay and retain above-chance linear cue decodability during the post-distractor delay.
2. Reduced inhibitory outgoing magnitude will increase distractor cost and alter E/I population activity more strongly than a matched random-population scaling control.
3. Recurrent disconnection will reduce accuracy more strongly at longer delays and reduce lag-1 state autocorrelation.
4. Added internal noise will increase response variance, worsen calibration, and reduce cue decodability.
5. Combined inhibition reduction and noise will exhibit a non-additive seed-level interaction on at least one preregistered primary outcome.
6. Mechanism-matched bounded rescue will improve the selected primary outcome without being interpreted as medication response.

## Primary outcomes

- Accuracy
- Distractor cost
- Linear target decodability
- State drift
- Functional-connectivity strength of hidden activity

Primary inference uses independently trained network seeds. Individual trials are repeated observations within a network and are not treated as independent biological replications.

## Secondary and explanatory outcomes

- Balanced accuracy and error stratification
- Bootstrap accuracy interval within each network-condition pair
- Brier score and expected calibration error
- Cue-representation separation
- Mean excitatory and inhibitory activity
- Functional-connectivity segregation
- Effective dimensionality
- Lag-1 state autocorrelation
- Effective recurrent spectral radius
- Recovery index

## Experimental factors

- Network seed: at least 10 independently initialized and trained circuits
- Delay: 400, 800, and 1200 ms in the confirmatory configuration
- Perturbation severity: predefined normalized grid
- Perturbation family: inhibition, matched random-population control, global disconnection, E-to-E disconnection, noise, recurrent gain, and combined inhibition-plus-noise
- Architecture comparator: GRU and LSTM behavioral baselines; these have no E/I interpretation

## Analysis plan

1. Freeze the healthy checkpoint using validation performance only.
2. Reuse deterministic evaluation trials across paired conditions within a seed.
3. Report full seed-level distributions and t-based confidence intervals across networks.
4. Compute paired condition-minus-healthy contrasts for preregistered outcomes.
5. Report paired standardized effect size (Cohen's dz).
6. Apply Holm correction within outcome families.
7. Test combined-perturbation interaction as combined - inhibition - noise + healthy.
8. Treat one-seed runs as engineering validation only; do not interpret inferential statistics.
9. Preserve failed runs and negative results in the experiment registry.

## Exclusion and failure criteria

- A trained network failing to meet the prespecified healthy-performance threshold is a failed training run, not evidence for a perturbation effect.
- Violated Dale signs, incorrect task labels, or failed zero-severity equivalence invalidate the affected run.
- Numerical non-finiteness invalidates the run and must be recorded by the failure-safe registry.
- Exclusions must be declared before inspecting confirmatory perturbation outcomes.

## External-validation gate

No empirical patient data are required for the core study. Any later COBRE or other neuroimaging extension must use subject-level splits, site-aware validation, documented preprocessing, data-use review, and a separate protocol. Computational hidden-state connectivity must not be presented as measured human fMRI.

