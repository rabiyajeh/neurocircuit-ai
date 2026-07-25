import torch

from neurocircuit_ai.config import ModelConfig
from neurocircuit_ai.model import EIRateRNN
from neurocircuit_ai.perturbations import (
    PERTURBATION_TYPES,
    PerturbationSpec,
    make_perturbation,
    removed_connection_fraction,
    rescue_perturbation,
)


def make_model():
    return EIRateRNN(3, 2, 20, ModelConfig(hidden_units=64))


def test_zero_severity_is_exactly_equivalent_for_every_mechanism():
    model = make_model()
    inputs = torch.randn(4, 10, 3)
    expected, expected_hidden = model(inputs)
    for kind in PERTURBATION_TYPES:
        actual, actual_hidden = model(inputs, make_perturbation(model, PerturbationSpec(kind, 0.0)))
        assert torch.equal(expected, actual)
        assert torch.equal(expected_hidden, actual_hidden)


def test_disconnection_parameter_effect_is_monotonic():
    model = make_model()
    removed = [
        removed_connection_fraction(
            make_perturbation(model, PerturbationSpec("recurrent_disconnection", severity, 99))
        )
        for severity in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert removed == sorted(removed)
    assert removed[0] == 0.0
    assert 0.35 < removed[-1] < 0.45


def test_full_rescue_returns_baseline_parameters():
    model = make_model()
    for kind in PERTURBATION_TYPES:
        rescued = rescue_perturbation(model, PerturbationSpec(kind, 0.75, 31), 1.0)
        baseline = make_perturbation(model, PerturbationSpec(kind, 0.0, 31))
        assert rescued.inhibition_scale == baseline.inhibition_scale
        assert rescued.noise_sigma == baseline.noise_sigma
        if baseline.recurrent_mask is not None:
            assert torch.equal(rescued.recurrent_mask, baseline.recurrent_mask)


def test_random_population_control_matches_inhibitory_population_count():
    model = make_model()
    perturbation = make_perturbation(
        model, PerturbationSpec("random_population_scaling", 0.5, 77)
    )
    assert perturbation.column_scale is not None
    changed = int((perturbation.column_scale < 1.0).sum().item())
    assert changed == model.hidden_size - model.n_excitatory
