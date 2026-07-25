import pandas as pd
import pytest

from neurocircuit_ai.statistics import analyze_experiment, holm_adjust


def synthetic_metrics() -> pd.DataFrame:
    rows = []
    for seed, healthy in enumerate((0.9, 0.92, 0.88), start=1):
        rows.append(
            dict(
                seed=seed,
                condition="healthy",
                perturbation="none",
                severity=0.0,
                rescue_fraction=0.0,
                delay_ms=400,
                metric="accuracy",
                value=healthy,
            )
        )
        effects = {
            "reduced_inhibition": -0.10,
            "neural_noise": -0.05,
            "combined_inhibition_noise": -0.15,
        }
        for kind, effect in effects.items():
            rows.append(
                dict(
                    seed=seed,
                    condition="perturbed",
                    perturbation=kind,
                    severity=0.5,
                    rescue_fraction=0.0,
                    delay_ms=400,
                    metric="accuracy",
                    value=healthy + effect,
                )
            )
    return pd.DataFrame(rows)


def test_holm_adjustment_is_monotonic_in_rank_order():
    adjusted = holm_adjust(pd.Series([0.01, 0.04, 0.03]).to_numpy())
    assert all(0 <= value <= 1 for value in adjusted)
    assert adjusted[0] <= adjusted[2] <= adjusted[1]


def test_seed_level_effects_and_factorial_interaction():
    analyses = analyze_experiment(synthetic_metrics(), ("accuracy",), alpha=0.05)
    effects = analyses["paired_effects"]
    inhibition = effects[effects.perturbation == "reduced_inhibition"].iloc[0]
    assert inhibition.mean_difference == pytest.approx(-0.10)
    assert inhibition.n_networks == 3
    interactions = analyses["interaction_tests"]
    assert len(interactions) == 1
    assert interactions.iloc[0].mean_difference == pytest.approx(0.0, abs=1e-12)

