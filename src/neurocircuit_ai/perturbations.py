from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .model import CircuitPerturbation, EIRateRNN


PERTURBATION_TYPES = (
    "reduced_inhibition",
    "random_population_scaling",
    "recurrent_disconnection",
    "excitatory_disconnection",
    "neural_noise",
    "reduced_gain",
    "combined_inhibition_noise",
)


@dataclass(frozen=True)
class PerturbationSpec:
    kind: str
    severity: float
    mask_seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in PERTURBATION_TYPES:
            raise ValueError(f"Unknown perturbation: {self.kind}")
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError("severity must be between 0 and 1")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def make_perturbation(model: EIRateRNN, spec: PerturbationSpec) -> CircuitPerturbation:
    if spec.kind == "reduced_inhibition":
        # Maximum configured severity halves inhibitory outgoing magnitude.
        return CircuitPerturbation(inhibition_scale=1.0 - 0.5 * spec.severity)
    if spec.kind == "neural_noise":
        return CircuitPerturbation(noise_sigma=0.5 * spec.severity)
    if spec.kind == "reduced_gain":
        return CircuitPerturbation(recurrent_gain=1.0 - 0.5 * spec.severity)
    if spec.kind == "combined_inhibition_noise":
        return CircuitPerturbation(
            inhibition_scale=1.0 - 0.5 * spec.severity,
            noise_sigma=0.5 * spec.severity,
        )
    if spec.kind == "random_population_scaling":
        generator = torch.Generator(device="cpu").manual_seed(spec.mask_seed)
        selected = torch.randperm(model.hidden_size, generator=generator)[
            : model.hidden_size - model.n_excitatory
        ]
        column_scale = torch.ones(model.hidden_size)
        column_scale[selected] = 1.0 - 0.5 * spec.severity
        return CircuitPerturbation(column_scale=column_scale)

    generator = torch.Generator(device="cpu").manual_seed(spec.mask_seed)
    random_values = torch.rand(model.hidden_size, model.hidden_size, generator=generator)
    if spec.kind == "excitatory_disconnection":
        keep = torch.ones(model.hidden_size, model.hidden_size, dtype=torch.bool)
        exc = model.n_excitatory
        keep[:exc, :exc] = random_values[:exc, :exc] >= (0.4 * spec.severity)
    else:
        keep = random_values >= (0.4 * spec.severity)
    keep.fill_diagonal_(False)
    return CircuitPerturbation(recurrent_mask=keep.to(dtype=torch.float32))


def rescue_perturbation(
    model: EIRateRNN,
    spec: PerturbationSpec,
    rescue_fraction: float,
) -> CircuitPerturbation:
    """Mechanism-matched bounded rescue; 0 is no rescue and 1 removes the perturbation."""
    if not 0 <= rescue_fraction <= 1:
        raise ValueError("rescue_fraction must be between 0 and 1")
    residual = spec.severity * (1.0 - rescue_fraction)
    return make_perturbation(model, PerturbationSpec(spec.kind, residual, spec.mask_seed))


def removed_connection_fraction(perturbation: CircuitPerturbation) -> float:
    if perturbation.recurrent_mask is None:
        return 0.0
    mask = perturbation.recurrent_mask
    off_diagonal = ~torch.eye(mask.shape[0], dtype=torch.bool, device=mask.device)
    return float(1.0 - mask[off_diagonal].float().mean().item())
