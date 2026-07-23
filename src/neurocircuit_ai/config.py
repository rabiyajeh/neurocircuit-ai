from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TaskConfig:
    dt_ms: int = 20
    fixation_ms: int = 300
    cue_ms: int = 200
    delay_ms: int = 800
    distractor_ms: int = 160
    post_distractor_delay_ms: int = 400
    probe_ms: int = 200
    distractor_probability: float = 0.5
    input_noise: float = 0.03


@dataclass(frozen=True)
class ModelConfig:
    hidden_units: int = 128
    excitatory_fraction: float = 0.8
    time_constant_ms: int = 100
    activation: str = "softplus"


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batches_per_epoch: int = 25
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    activity_regularization: float = 1e-4
    validation_trials: int = 2048
    patience: int = 15
    delay_curriculum_ms: tuple[int, ...] = ()


@dataclass(frozen=True)
class EvaluationConfig:
    trials: int = 4096
    decode_trials: int = 2000
    delay_sweep_ms: tuple[int, ...] = (800,)
    bootstrap_samples: int = 1000
    calibration_bins: int = 10


@dataclass(frozen=True)
class PerturbationStudyConfig:
    severities: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)
    types: tuple[str, ...] = (
        "reduced_inhibition",
        "recurrent_disconnection",
        "neural_noise",
    )


@dataclass(frozen=True)
class BaselineConfig:
    enabled: bool = False
    types: tuple[str, ...] = ("gru", "lstm")


@dataclass(frozen=True)
class StatisticalConfig:
    alpha: float = 0.05
    primary_metrics: tuple[str, ...] = (
        "accuracy",
        "distractor_cost",
        "target_decoding",
        "state_drift",
        "functional_connectivity_strength",
    )


@dataclass(frozen=True)
class RescueStudyConfig:
    candidates: int = 6


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str = "neurocircuit_experiment"
    output_dir: str = "outputs"
    device: str = "cpu"
    seeds: tuple[int, ...] = (11,)
    task: TaskConfig = field(default_factory=TaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    perturbations: PerturbationStudyConfig = field(default_factory=PerturbationStudyConfig)
    rescue: RescueStudyConfig = field(default_factory=RescueStudyConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    statistics: StatisticalConfig = field(default_factory=StatisticalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(
        experiment_name=raw.get("experiment_name", "neurocircuit_experiment"),
        output_dir=raw.get("output_dir", "outputs"),
        device=raw.get("device", "cpu"),
        seeds=tuple(raw.get("seeds", [11])),
        task=TaskConfig(**raw.get("task", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(
            **{
                **raw.get("training", {}),
                "delay_curriculum_ms": tuple(
                    raw.get("training", {}).get("delay_curriculum_ms", [])
                ),
            }
        ),
        evaluation=EvaluationConfig(
            **{
                **raw.get("evaluation", {}),
                "delay_sweep_ms": tuple(
                    raw.get("evaluation", {}).get(
                        "delay_sweep_ms", [raw.get("task", {}).get("delay_ms", 800)]
                    )
                ),
            }
        ),
        perturbations=PerturbationStudyConfig(
            severities=tuple(raw.get("perturbations", {}).get("severities", [0.0, 0.5])),
            types=tuple(raw.get("perturbations", {}).get("types", [])),
        ),
        rescue=RescueStudyConfig(**raw.get("rescue", {})),
        baselines=BaselineConfig(
            enabled=raw.get("baselines", {}).get("enabled", False),
            types=tuple(raw.get("baselines", {}).get("types", ["gru", "lstm"])),
        ),
        statistics=StatisticalConfig(
            alpha=raw.get("statistics", {}).get("alpha", 0.05),
            primary_metrics=tuple(
                raw.get("statistics", {}).get(
                    "primary_metrics", StatisticalConfig().primary_metrics
                )
            ),
        ),
    )


def validate_config(config: ExperimentConfig) -> list[str]:
    """Return non-fatal design warnings and raise on invalid experiment definitions."""
    if not config.seeds:
        raise ValueError("At least one independent network seed is required")
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("Network seeds must be unique")
    if not 0 < config.model.excitatory_fraction < 1:
        raise ValueError("model.excitatory_fraction must be between 0 and 1")
    if any(delay <= 0 or delay % config.task.dt_ms for delay in config.evaluation.delay_sweep_ms):
        raise ValueError("Every evaluation delay must be positive and divisible by task.dt_ms")
    if any(delay <= 0 or delay % config.task.dt_ms for delay in config.training.delay_curriculum_ms):
        raise ValueError("Every curriculum delay must be positive and divisible by task.dt_ms")
    if config.evaluation.bootstrap_samples < 100:
        raise ValueError("evaluation.bootstrap_samples must be at least 100")
    if not 2 <= config.evaluation.calibration_bins <= 100:
        raise ValueError("evaluation.calibration_bins must be between 2 and 100")
    if not 0 < config.statistics.alpha < 1:
        raise ValueError("statistics.alpha must be between 0 and 1")
    warnings = []
    if len(config.seeds) < 10:
        warnings.append(
            "Fewer than 10 independent network seeds: suitable for engineering validation, "
            "not confirmatory inference."
        )
    if config.evaluation.trials < 1000:
        warnings.append("Fewer than 1000 evaluation trials may yield imprecise behavioral estimates.")
    return warnings
