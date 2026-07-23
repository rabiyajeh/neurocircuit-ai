import torch

from neurocircuit_ai.config import ModelConfig
from neurocircuit_ai.model import CircuitPerturbation, EIRateRNN


def make_model() -> EIRateRNN:
    torch.manual_seed(1)
    return EIRateRNN(3, 2, 20, ModelConfig(hidden_units=20))


def test_dale_outgoing_signs_are_structural():
    model = make_model()
    assert model.sign_constraints_valid()
    weight = model.recurrent_weight
    assert bool((weight[:, : model.n_excitatory] >= 0).all())
    assert bool((weight[:, model.n_excitatory :] <= 0).all())
    assert bool((weight.diagonal() == 0).all())


def test_forward_returns_time_resolved_activity_and_gradients():
    model = make_model()
    inputs = torch.randn(8, 12, 3)
    logits, hidden = model(inputs)
    assert logits.shape == (8, 12, 2)
    assert hidden.shape == (8, 12, 20)
    logits.mean().backward()
    assert model.recurrent_raw.grad is not None


def test_inhibition_scaling_only_changes_inhibitory_columns():
    model = make_model()
    baseline = model.effective_weight()
    scaled = model.effective_weight(CircuitPerturbation(inhibition_scale=0.6))
    assert torch.equal(baseline[:, : model.n_excitatory], scaled[:, : model.n_excitatory])
    assert torch.allclose(
        scaled[:, model.n_excitatory :], baseline[:, model.n_excitatory :] * 0.6
    )

