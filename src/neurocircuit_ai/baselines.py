from __future__ import annotations

import torch
from torch import nn


class GatedBaseline(nn.Module):
    """GRU/LSTM behavioral comparator without E/I or circuit-level interpretation."""

    is_biological_circuit = False

    def __init__(self, kind: str, input_size: int, output_size: int, hidden_size: int):
        super().__init__()
        if kind not in {"gru", "lstm"}:
            raise ValueError("Baseline kind must be 'gru' or 'lstm'")
        self.kind = kind
        self.hidden_size = hidden_size
        recurrent_class = nn.GRU if kind == "gru" else nn.LSTM
        self.recurrent = recurrent_class(input_size, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(
        self,
        inputs: torch.Tensor,
        perturbation=None,
        noise_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del perturbation, noise_generator
        hidden, _ = self.recurrent(inputs)
        return self.readout(hidden), hidden

    def sign_constraints_valid(self, atol: float = 1e-7) -> bool:
        del atol
        return True
