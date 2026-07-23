from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis import evaluate_model, recovery_index
from .baselines import GatedBaseline
from .config import ExperimentConfig, validate_config
from .model import EIRateRNN
from .perturbations import PerturbationSpec, make_perturbation, rescue_perturbation
from .registry import ExperimentRegistry
from .reporting import generate_research_report
from .statistics import analyze_experiment
from .task import DelayedMatchTask
from .training import train_healthy_model
from .utils import set_seed


def _metric_rows(
    metrics: dict[str, float],
    seed: int,
    condition: str,
    perturbation_type: str,
    severity: float,
    delay_ms: int,
    rescue_fraction: float = 0.0,
    architecture: str = "ei_rnn",
) -> list[dict[str, Any]]:
    return [
        {
            "seed": seed,
            "architecture": architecture,
            "condition": condition,
            "perturbation": perturbation_type,
            "severity": severity,
            "rescue_fraction": rescue_fraction,
            "delay_ms": delay_ms,
            "metric": metric,
            "value": value,
        }
        for metric, value in metrics.items()
    ]


def _evaluation_options(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "device": config.device,
        "decode_trials": config.evaluation.decode_trials,
        "bootstrap_samples": config.evaluation.bootstrap_samples,
        "calibration_bins": config.evaluation.calibration_bins,
    }


def _run_baselines(
    config: ExperimentConfig,
    registry: ExperimentRegistry,
    task: DelayedMatchTask,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    for offset, kind in enumerate(config.baselines.types, start=1):
        baseline_seed = seed + offset * 100_000
        set_seed(baseline_seed)
        model = GatedBaseline(
            kind,
            task.input_size,
            task.output_size,
            config.model.hidden_units,
        )
        trained = train_healthy_model(
            model, task, config.training, baseline_seed, config.device
        )
        history_rows.extend(
            {"seed": seed, "architecture": kind, **row} for row in trained.history
        )
        registry.save_checkpoint(
            seed,
            trained.model,
            {
                "seed": seed,
                "training_seed": baseline_seed,
                "architecture": kind,
                "best_epoch": trained.best_epoch,
                "best_validation_accuracy": trained.best_validation_accuracy,
                "interpretation": "Behavioral comparator; no E/I circuit interpretation.",
            },
            label=kind,
        )
        for delay_ms in config.evaluation.delay_sweep_ms:
            evaluation_task = task.with_delay(delay_ms)
            result = evaluate_model(
                trained.model,
                evaluation_task,
                config.evaluation.trials,
                seed + 20_000,
                **_evaluation_options(config),
            )
            metric_rows.extend(
                _metric_rows(
                    result.metrics,
                    seed,
                    "baseline",
                    kind,
                    0.0,
                    delay_ms,
                    architecture=kind,
                )
            )
    return metric_rows, history_rows


def run_experiment(config: ExperimentConfig) -> Path:
    warnings = validate_config(config)
    registry = ExperimentRegistry(config)
    task = DelayedMatchTask(config.task)
    all_metrics: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []
    seed_summaries = []

    try:
        for seed in config.seeds:
            set_seed(seed)
            model = EIRateRNN(
                task.input_size,
                task.output_size,
                config.task.dt_ms,
                config.model,
            )
            trained = train_healthy_model(model, task, config.training, seed, config.device)
            all_history.extend(
                {"seed": seed, "architecture": "ei_rnn", **row}
                for row in trained.history
            )
            registry.save_checkpoint(
                seed,
                trained.model,
                {
                    "seed": seed,
                    "architecture": "ei_rnn",
                    "best_epoch": trained.best_epoch,
                    "best_validation_accuracy": trained.best_validation_accuracy,
                    "sign_constraints_valid": trained.model.sign_constraints_valid(),
                },
            )

            training_delay_accuracy = float("nan")
            evaluation_seed = seed + 20_000
            for delay_ms in config.evaluation.delay_sweep_ms:
                evaluation_task = task.with_delay(delay_ms)
                healthy = evaluate_model(
                    trained.model,
                    evaluation_task,
                    config.evaluation.trials,
                    evaluation_seed,
                    **_evaluation_options(config),
                )
                all_metrics.extend(
                    _metric_rows(healthy.metrics, seed, "healthy", "none", 0.0, delay_ms)
                )
                if delay_ms == config.task.delay_ms:
                    training_delay_accuracy = healthy.metrics["accuracy"]

                for kind in config.perturbations.types:
                    for severity in config.perturbations.severities:
                        spec = PerturbationSpec(kind, severity, mask_seed=seed + 40_000)
                        perturbed = evaluate_model(
                            trained.model,
                            evaluation_task,
                            config.evaluation.trials,
                            evaluation_seed,
                            make_perturbation(trained.model, spec),
                            **_evaluation_options(config),
                        )
                        all_metrics.extend(
                            _metric_rows(
                                perturbed.metrics,
                                seed,
                                "perturbed",
                                kind,
                                severity,
                                delay_ms,
                            )
                        )

                    rescue_severity = max(config.perturbations.severities)
                    rescue_spec = PerturbationSpec(
                        kind, rescue_severity, mask_seed=seed + 40_000
                    )
                    perturbed_accuracy = evaluate_model(
                        trained.model,
                        evaluation_task,
                        config.evaluation.trials,
                        evaluation_seed,
                        make_perturbation(trained.model, rescue_spec),
                        **_evaluation_options(config),
                    ).metrics["accuracy"]
                    for fraction in np.linspace(0.0, 1.0, config.rescue.candidates):
                        rescued = evaluate_model(
                            trained.model,
                            evaluation_task,
                            config.evaluation.trials,
                            evaluation_seed,
                            rescue_perturbation(
                                trained.model, rescue_spec, float(fraction)
                            ),
                            **_evaluation_options(config),
                        )
                        rescued.metrics["recovery_index"] = recovery_index(
                            healthy.metrics["accuracy"],
                            perturbed_accuracy,
                            rescued.metrics["accuracy"],
                        )
                        all_metrics.extend(
                            _metric_rows(
                                rescued.metrics,
                                seed,
                                "rescue",
                                kind,
                                rescue_severity,
                                delay_ms,
                                float(fraction),
                            )
                        )

            if config.baselines.enabled:
                baseline_metrics, baseline_history = _run_baselines(
                    config, registry, task, seed
                )
                all_metrics.extend(baseline_metrics)
                all_history.extend(baseline_history)

            seed_summaries.append(
                {
                    "seed": seed,
                    "healthy_accuracy_at_training_delay": training_delay_accuracy,
                    "best_validation_accuracy": trained.best_validation_accuracy,
                }
            )
            registry.write_history(all_history)
            registry.write_metrics(all_metrics)

        metrics_frame = pd.DataFrame(all_metrics)
        analyses = analyze_experiment(
            metrics_frame,
            config.statistics.primary_metrics,
            config.statistics.alpha,
        )
        for name, frame in analyses.items():
            registry.write_analysis(name, frame)
        generate_research_report(
            registry.path, config, metrics_frame, analyses["paired_effects"]
        )
        registry.finalize(
            {
                "seeds_completed": len(config.seeds),
                "mean_healthy_accuracy_at_training_delay": float(
                    np.nanmean(
                        [
                            item["healthy_accuracy_at_training_delay"]
                            for item in seed_summaries
                        ]
                    )
                ),
                "design_warnings": warnings,
                "seed_results": seed_summaries,
            }
        )
        return registry.path
    except Exception as error:
        registry.write_history(all_history)
        registry.write_metrics(all_metrics)
        registry.fail(error)
        raise
