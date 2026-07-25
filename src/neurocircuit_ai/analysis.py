from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

from .model import CircuitPerturbation
from .task import DelayedMatchTask, TrialBatch
from .training import decision_logits


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    predictions: np.ndarray
    targets: np.ndarray


def recovery_index(healthy: float, perturbed: float, rescued: float) -> float:
    denominator = healthy - perturbed
    if abs(denominator) < 1e-12:
        return 0.0
    return float((rescued - perturbed) / denominator)


def _bootstrap_accuracy_interval(
    correct: np.ndarray, samples: int, seed: int, confidence: float = 0.95
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(correct), size=(samples, len(correct)))
    estimates = correct[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(estimates, [tail, 1.0 - tail])
    return float(low), float(high)


def _expected_calibration_error(
    probabilities: np.ndarray, targets: np.ndarray, bins: int
) -> float:
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = predicted == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def _connectivity_metrics(
    hidden: torch.Tensor,
    model,
) -> dict[str, float]:
    values = hidden.detach().cpu().numpy()
    flattened = values.reshape(-1, values.shape[-1])
    standard_deviation = flattened.std(axis=0)
    valid = standard_deviation > 1e-8
    if valid.sum() < 2:
        return {
            "functional_connectivity_strength": 0.0,
            "functional_connectivity_segregation": 0.0,
            "effective_dimensionality": 1.0,
            "lag1_state_autocorrelation": 0.0,
        }
    standardized = (flattened[:, valid] - flattened[:, valid].mean(axis=0)) / standard_deviation[valid]
    correlation = np.corrcoef(standardized, rowvar=False)
    off_diagonal = ~np.eye(correlation.shape[0], dtype=bool)
    strength = float(np.abs(correlation[off_diagonal]).mean())

    covariance = np.cov(standardized, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance).clip(min=0)
    denominator = float(np.square(eigenvalues).sum())
    dimensionality = (
        float(eigenvalues.sum() ** 2 / denominator) if denominator > 1e-12 else 1.0
    )

    segregation = 0.0
    if getattr(model, "is_biological_circuit", False) and valid.all():
        exc = model.n_excitatory
        ee = np.abs(correlation[:exc, :exc])
        ii = np.abs(correlation[exc:, exc:])
        ei = np.abs(correlation[:exc, exc:])
        within_values = np.concatenate(
            [ee[~np.eye(ee.shape[0], dtype=bool)], ii[~np.eye(ii.shape[0], dtype=bool)]]
        )
        segregation = float(within_values.mean() - ei.mean())

    if values.shape[1] > 1:
        previous = values[:, :-1].reshape(-1, values.shape[-1])
        following = values[:, 1:].reshape(-1, values.shape[-1])
        numerator = ((previous - previous.mean(0)) * (following - following.mean(0))).mean(0)
        scale = previous.std(0) * following.std(0)
        lag1 = float(np.mean(numerator[scale > 1e-8] / scale[scale > 1e-8]))
    else:
        lag1 = 0.0
    return {
        "functional_connectivity_strength": strength,
        "functional_connectivity_segregation": segregation,
        "effective_dimensionality": dimensionality,
        "lag1_state_autocorrelation": lag1,
    }


def _target_decodability(hidden: np.ndarray, cue: np.ndarray, seed: int) -> float:
    if len(np.unique(cue)) < 2:
        return float("nan")
    x_train, x_test, y_train, y_test = train_test_split(
        hidden, cue, test_size=0.3, random_state=seed, stratify=cue
    )
    decoder = LogisticRegression(max_iter=500, random_state=seed)
    decoder.fit(x_train, y_train)
    return float(decoder.score(x_test, y_test))


@torch.no_grad()
def evaluate_model(
    model,
    task: DelayedMatchTask,
    trials: int,
    seed: int,
    perturbation: CircuitPerturbation | None = None,
    device: str = "cpu",
    decode_trials: int | None = None,
    bootstrap_samples: int = 1000,
    calibration_bins: int = 10,
) -> EvaluationResult:
    model.eval()
    batch: TrialBatch = task.generate(trials, seed=seed, device=device)
    noise_generator = torch.Generator(device=device).manual_seed(seed + 31_337)
    logits, hidden = model(batch.inputs, perturbation, noise_generator=noise_generator)
    summary_logits = decision_logits(logits, batch.decision_mask)
    probabilities = summary_logits.softmax(dim=-1)
    predictions = summary_logits.argmax(dim=-1)

    y_true = batch.targets.cpu().numpy()
    y_pred = predictions.cpu().numpy()
    has_distractor = batch.has_distractor.cpu().numpy()
    correct = y_true == y_pred
    accuracy = float(correct.mean())
    accuracy_ci_low, accuracy_ci_high = _bootstrap_accuracy_interval(
        correct, bootstrap_samples, seed + 71_111
    )
    balanced = float(balanced_accuracy_score(y_true, y_pred))
    with_distractor = float((y_true[has_distractor] == y_pred[has_distractor]).mean())
    without_distractor = float((y_true[~has_distractor] == y_pred[~has_distractor]).mean())

    delay_start = task.periods["delay_1"].start
    delay_end = task.periods["delay_2"].stop - 1
    delay_representation = hidden[:, task.periods["delay_2"], :].mean(dim=1)
    state_drift = torch.linalg.vector_norm(
        hidden[:, delay_end] - hidden[:, delay_start], dim=-1
    ).mean()
    if getattr(model, "is_biological_circuit", False):
        e_activity = float(hidden[..., : model.n_excitatory].mean().item())
        i_activity = float(hidden[..., model.n_excitatory :].mean().item())
    else:
        e_activity = float(hidden.mean().item())
        i_activity = float("nan")
    confidence_variance = probabilities[:, 1].var(unbiased=False)
    decode_count = min(trials, decode_trials or trials)
    target_decoding = _target_decodability(
        delay_representation[:decode_count].cpu().numpy(),
        batch.cue[:decode_count].cpu().numpy(),
        seed,
    )

    probability_values = probabilities.cpu().numpy()
    brier_score = float(np.square(probability_values[:, 1] - y_true).mean())
    calibration_error = _expected_calibration_error(
        probability_values, y_true, calibration_bins
    )
    cue_zero = delay_representation[batch.cue == 0]
    cue_one = delay_representation[batch.cue == 1]
    centroid_distance = torch.linalg.vector_norm(cue_zero.mean(0) - cue_one.mean(0))
    pooled_spread = 0.5 * (cue_zero.std(0).mean() + cue_one.std(0).mean())
    normalized_separation = float((centroid_distance / pooled_spread.clamp_min(1e-8)).item())
    connectivity = _connectivity_metrics(hidden[:, task.periods["delay_2"], :], model)

    spectral_radius = float("nan")
    if getattr(model, "is_biological_circuit", False):
        spectral_radius = float(
            torch.linalg.eigvals(model.effective_weight(perturbation)).abs().max().item()
        )

    metrics = {
        "accuracy": accuracy,
        "accuracy_ci_low": accuracy_ci_low,
        "accuracy_ci_high": accuracy_ci_high,
        "balanced_accuracy": balanced,
        "distractor_cost": without_distractor - with_distractor,
        "accuracy_with_distractor": with_distractor,
        "accuracy_without_distractor": without_distractor,
        "target_decoding": target_decoding,
        "cue_representation_separation": normalized_separation,
        "state_drift": float(state_drift.item()),
        "excitatory_activity": e_activity,
        "inhibitory_activity": i_activity,
        "response_variance": float(confidence_variance.item()),
        "brier_score": brier_score,
        "expected_calibration_error": calibration_error,
        "effective_spectral_radius": spectral_radius,
        **connectivity,
    }
    return EvaluationResult(metrics, y_pred, y_true)
