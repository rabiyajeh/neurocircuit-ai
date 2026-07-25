# Optional Empirical Neuroimaging Extension

This extension is intentionally outside the core release.

The supplied Diagnostics review lists COBRE as an open schizophrenia neuroimaging resource, and the supplied Brain Sciences viewpoint emphasizes fMRI connectivity, heterogeneity, and external validation. A future empirical comparison may therefore use approved COBRE access, but only after the synthetic model and hypotheses are frozen.

## Minimum prerequisites

1. Approve a separate protocol and data-governance checklist.
2. Pin a documented preprocessing workflow for motion correction, nuisance regression, temporal filtering, parcellation, and quality control.
3. Split by subject, never by scan window.
4. Report motion, age, sex, site, medication, and acquisition confounds where available.
5. Use nested cross-validation for model selection and an untouched final evaluation set.
6. Compare qualitative network signatures rather than forcing one-to-one unit-to-region mappings.
7. Mark every empirical result as exploratory until externally validated.

## Explicit non-goals

- Patient-level diagnosis
- Treatment-response prediction
- Digital twins
- Direct parameter fitting to medication or neurotransmitter levels
- Claims that synthetic hidden-state connectivity is fMRI BOLD connectivity

