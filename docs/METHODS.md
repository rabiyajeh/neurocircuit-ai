# Methods

## Cognitive task

Each synthetic trial contains fixation, cue, first delay, optional distractor, second delay, and probe periods. Cue and probe are binary categorical stimuli. The target is match versus non-match. Independent deterministic seeds generate training, validation, and test trials.

Delay robustness uses curriculum training over the prespecified delay set. Generalization is evaluated on the same frozen checkpoint by changing only the first memory delay while retaining all other task settings. Checkpoint selection uses the mean validation accuracy across curriculum delays, preventing selection for one privileged timing condition.

## E/I rate recurrent network

The continuous-time update is:

```text
h[t+1] = (1 - alpha) h[t] + alpha phi(W_rec h[t] + W_in x[t] + b + epsilon[t])
alpha = dt / tau
```

The recurrent matrix is parameterized as a non-negative squared magnitude multiplied by a fixed presynaptic Dale sign. Columns therefore retain excitatory or inhibitory outgoing signs after every optimizer update. The default split is 80% excitatory and 20% inhibitory.

Initial recurrent magnitudes balance expected total excitation and inhibition and keep the random bulk near, but below, a unit spectral radius. This prevents the uncontrolled positive feedback found during the first end-to-end engineering run.

## Perturbations

All severities are normalized to `[0, 1]`; severity zero must reproduce the reference circuit exactly.

| Family | Exact computational operation | Role |
|---|---|---|
| Reduced inhibition | Scale inhibitory presynaptic columns down by up to 50% | E/I hypothesis |
| Random population scaling | Scale the same number of randomly selected presynaptic columns | Matched population/parameter control |
| Recurrent disconnection | Mask up to 40% of all off-diagonal recurrent connections | Global dysconnection |
| Excitatory disconnection | Mask up to 40% of E-to-E connections | Structured dysconnection |
| Neural noise | Add Gaussian drive noise up to sigma 0.5 | State instability |
| Reduced gain | Scale all recurrent weights down by up to 50% | Generic gain control |
| Combined | Apply inhibition reduction and noise at the same normalized severity | Interaction hypothesis |

Masks are deterministic and nested within seed: increasing severity never restores a connection removed at a lower severity.

## Behavioral and calibration measurements

Accuracy, balanced accuracy, distractor-stratified accuracy, distractor cost, response variance, Brier score, and expected calibration error are computed from the probe-period mean logits. Trial-level bootstrap intervals describe precision within a trained network; the independent inference unit remains the network seed.

## Representational and network measurements

Linear target decodability is evaluated on held-out trials using post-distractor delay activity. Cue-representation separation is the distance between cue-conditioned centroids normalized by pooled unit spread. State drift measures displacement across the memory period.

Functional connectivity is the correlation matrix of hidden-unit activity during the post-distractor delay. Reported summaries include mean absolute off-diagonal correlation, E/I within-versus-between segregation, effective dimensionality, and lag-1 state autocorrelation. These are model-state measurements and are not BOLD fMRI.

The effective spectral radius is computed from the perturbed recurrent matrix as a stability-oriented explanatory measurement.

## Statistical analysis

Metrics are stored in long format. Aggregate tables report network count, mean, standard deviation, standard error, and t-based confidence intervals. Paired seed-level effects compare perturbation with the healthy circuit under the same delay and seed. Holm correction controls family-wise error. The factorial interaction contrast is:

```text
combined - reduced_inhibition - neural_noise + healthy
```

## Baselines

GRU and LSTM comparators determine whether task performance requires the interpretable E/I architecture. They are behavioral controls only and do not receive circuit perturbations or biological labels.
