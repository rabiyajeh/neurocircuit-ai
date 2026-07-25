import torch

from neurocircuit_ai.baselines import GatedBaseline


def test_gated_baselines_produce_time_resolved_outputs():
    inputs = torch.randn(5, 9, 3)
    for kind in ("gru", "lstm"):
        model = GatedBaseline(kind, 3, 2, 12)
        logits, hidden = model(inputs)
        assert logits.shape == (5, 9, 2)
        assert hidden.shape == (5, 9, 12)
        assert model.sign_constraints_valid()

