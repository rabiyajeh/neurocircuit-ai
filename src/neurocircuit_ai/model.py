from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


@dataclass(frozen=True)
class CircuitPerturbation:
    inhibition_scale: float = 1.0
    column_scale: torch.Tensor | None = None
    recurrent_mask: torch.Tensor | None = None
    recurrent_gain: float = 1.0
    noise_sigma: float = 0.0


class EIRateRNN(nn.Module):
    """Continuous-time rate RNN with Dale-style outgoing sign constraints."""

    is_biological_circuit = True

    def __init__(
        self,
        input_size: int,
        output_size: int,
        dt_ms: int,
        config: ModelConfig,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = config.hidden_units
        self.alpha = dt_ms / config.time_constant_ms
        if not 0 < self.alpha <= 1:
            raise ValueError("dt_ms / time_constant_ms must be in (0, 1]")
        if config.activation not in {"relu", "softplus"}:
            raise ValueError("activation must be 'relu' or 'softplus'")
        self.activation_name = config.activation

        n_exc = int(round(config.hidden_units * config.excitatory_fraction))
        n_exc = min(max(n_exc, 1), config.hidden_units - 1)
        signs = torch.ones(config.hidden_units)
        signs[n_exc:] = -1.0
        self.register_buffer("dale_signs", signs)
        self.register_buffer("no_self_mask", 1.0 - torch.eye(config.hidden_units))
        self.n_excitatory = n_exc

        self.input = nn.Linear(input_size, config.hidden_units)
        self.recurrent_raw = nn.Parameter(torch.empty(config.hidden_units, config.hidden_units))
        self.recurrent_bias = nn.Parameter(torch.zeros(config.hidden_units))
        self.readout = nn.Linear(config.hidden_units, output_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.zeros_(self.input.bias)
        # Balance expected total excitation and inhibition while keeping the
        # random bulk close to (but below) unit spectral radius. With an 80/20
        # split, inhibitory magnitudes are approximately four times larger.
        gain = 0.45
        initial = torch.randn_like(self.recurrent_raw).abs() * gain / math.sqrt(
            self.hidden_size
        )
        inhibitory_multiplier = self.n_excitatory / (self.hidden_size - self.n_excitatory)
        initial[:, self.n_excitatory :] *= inhibitory_multiplier
        initial *= self.no_self_mask
        with torch.no_grad():
            # Squared magnitudes keep signs structural without the very small
            # gradients produced by inverse-softplus initialization near zero.
            self.recurrent_raw.copy_(initial.sqrt())
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    @property
    def recurrent_weight(self) -> torch.Tensor:
        # W[post, pre]: every presynaptic column has a fixed outgoing sign.
        magnitude = self.recurrent_raw.square() * self.no_self_mask
        return magnitude * self.dale_signs.unsqueeze(0)

    def effective_weight(self, perturbation: CircuitPerturbation | None = None) -> torch.Tensor:
        perturbation = perturbation or CircuitPerturbation()
        weight = self.recurrent_weight
        column_scale = torch.ones(self.hidden_size, device=weight.device, dtype=weight.dtype)
        column_scale[self.n_excitatory :] = perturbation.inhibition_scale
        if perturbation.column_scale is not None:
            column_scale = column_scale * perturbation.column_scale.to(
                device=weight.device, dtype=weight.dtype
            )
        weight = weight * column_scale.unsqueeze(0) * perturbation.recurrent_gain
        if perturbation.recurrent_mask is not None:
            weight = weight * perturbation.recurrent_mask.to(weight.device)
        return weight

    def _activation(self, value: torch.Tensor) -> torch.Tensor:
        return F.softplus(value) if self.activation_name == "softplus" else F.relu(value)

    def forward(
        self,
        inputs: torch.Tensor,
        perturbation: CircuitPerturbation | None = None,
        noise_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        perturbation = perturbation or CircuitPerturbation()
        batch, steps, _ = inputs.shape
        state = torch.zeros(batch, self.hidden_size, device=inputs.device, dtype=inputs.dtype)
        weight = self.effective_weight(perturbation)
        states = []
        for step in range(steps):
            drive = self.input(inputs[:, step]) + F.linear(state, weight, self.recurrent_bias)
            if perturbation.noise_sigma > 0:
                noise = torch.randn(
                    state.shape,
                    generator=noise_generator,
                    device=state.device,
                    dtype=state.dtype,
                )
                drive = drive + perturbation.noise_sigma * noise
            candidate = self._activation(drive)
            state = (1.0 - self.alpha) * state + self.alpha * candidate
            states.append(state)
        hidden = torch.stack(states, dim=1)
        return self.readout(hidden), hidden

    def sign_constraints_valid(self, atol: float = 1e-7) -> bool:
        weight = self.recurrent_weight.detach()
        excitatory_ok = bool(torch.all(weight[:, : self.n_excitatory] >= -atol))
        inhibitory_ok = bool(torch.all(weight[:, self.n_excitatory :] <= atol))
        return excitatory_ok and inhibitory_ok
