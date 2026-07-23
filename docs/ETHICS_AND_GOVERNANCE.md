# Ethics, Safety, and Governance

## Current data boundary

The core platform generates synthetic task trials and accepts no patient data. It must not request names, clinical records, EEG, ECG, speech, social-media content, MRI, or genomic data in its first release.

## Prohibited claims

- Do not diagnose or screen a person for schizophrenia.
- Do not describe a perturbed circuit as a patient or a "schizophrenic brain."
- Do not equate hidden units with literal neurons or parameters with neurotransmitter concentrations.
- Do not infer treatment, medication, dosage, safety, or efficacy.
- Do not claim that one computational perturbation establishes disease causation.
- Do not describe hidden-state correlations as measured fMRI connectivity.

## Required communication

Every report and interface must state the exact mathematical operation before any biological analogy. Negative results, seed variability, failed training, uncertainty, and alternative explanations must be visible.

## Empirical-data governance gate

Before adding human data, document the lawful access basis, consent or data-use terms, ethics review, data minimization, retention, deletion, access control, de-identification, re-identification risk, demographic representation, site effects, and external-validation plan.

Models trained on one site must not be represented as generalizable without held-out-site testing. Subject identity must never cross train, validation, and test partitions. Any clinical-facing work requires domain experts and independent validation beyond this software project.

## Evidence limitations

The supplied publications are reviews/viewpoints. They motivate priorities but do not provide direct patient-level validation data for this model. Their reported classifier performance must not be transferred to NeuroCircuit-AI.

