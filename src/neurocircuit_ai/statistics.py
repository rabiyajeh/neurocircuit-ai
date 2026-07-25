from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm family-wise error correction without an extra stats dependency."""
    adjusted = np.full(len(p_values), np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(p_values))
    if not len(finite_indices):
        return adjusted
    ordered = finite_indices[np.argsort(p_values[finite_indices])]
    running = 0.0
    count = len(ordered)
    for rank, index in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def _difference_summary(values: np.ndarray, alpha: float) -> dict[str, float]:
    values = values[np.isfinite(values)]
    count = len(values)
    mean = float(values.mean()) if count else float("nan")
    standard_deviation = float(values.std(ddof=1)) if count > 1 else float("nan")
    standard_error = standard_deviation / math.sqrt(count) if count > 1 else float("nan")
    if count > 1 and standard_deviation > 0:
        critical = float(stats.t.ppf(1 - alpha / 2, count - 1))
        low, high = mean - critical * standard_error, mean + critical * standard_error
        statistic, p_value = stats.ttest_1samp(values, 0.0)
        effect_size = mean / standard_deviation
    else:
        low = high = p_value = effect_size = float("nan")
        statistic = float("nan")
    return {
        "n_networks": count,
        "mean_difference": mean,
        "standard_deviation": standard_deviation,
        "standard_error": standard_error,
        "ci_low": float(low),
        "ci_high": float(high),
        "t_statistic": float(statistic),
        "p_value": float(p_value),
        "cohen_dz": float(effect_size),
    }


def aggregate_metrics(metrics: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    group_columns = [
        "condition",
        "perturbation",
        "severity",
        "rescue_fraction",
        "delay_ms",
        "metric",
    ]
    rows = []
    for keys, group in metrics.groupby(group_columns, dropna=False):
        values = pd.to_numeric(group.value, errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        count = len(values)
        mean = float(values.mean()) if count else float("nan")
        standard_deviation = float(values.std(ddof=1)) if count > 1 else float("nan")
        sem = standard_deviation / math.sqrt(count) if count > 1 else float("nan")
        if count > 1:
            critical = float(stats.t.ppf(1 - alpha / 2, count - 1))
            low, high = mean - critical * sem, mean + critical * sem
        else:
            low = high = float("nan")
        rows.append(
            {
                **dict(zip(group_columns, keys, strict=True)),
                "n_networks": count,
                "mean": mean,
                "standard_deviation": standard_deviation,
                "standard_error": sem,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def paired_effects(
    metrics: pd.DataFrame,
    primary_metrics: tuple[str, ...],
    alpha: float = 0.05,
) -> pd.DataFrame:
    selected = metrics[metrics.metric.isin(primary_metrics)].copy()
    healthy = selected[selected.condition == "healthy"][
        ["seed", "delay_ms", "metric", "value"]
    ].rename(columns={"value": "healthy_value"})
    perturbed = selected[selected.condition == "perturbed"]
    merged = perturbed.merge(healthy, on=["seed", "delay_ms", "metric"], how="inner")
    rows = []
    group_columns = ["perturbation", "severity", "delay_ms", "metric"]
    for keys, group in merged.groupby(group_columns, dropna=False):
        differences = (
            pd.to_numeric(group.value, errors="coerce")
            - pd.to_numeric(group.healthy_value, errors="coerce")
        ).to_numpy(dtype=float)
        rows.append({**dict(zip(group_columns, keys, strict=True)), **_difference_summary(differences, alpha)})
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["p_holm"] = np.nan
    for _, indices in result.groupby("metric").groups.items():
        result.loc[indices, "p_holm"] = holm_adjust(result.loc[indices, "p_value"].to_numpy())
    result["significant_holm"] = result.p_holm < alpha
    return result


def interaction_tests(
    metrics: pd.DataFrame,
    primary_metrics: tuple[str, ...],
    alpha: float = 0.05,
) -> pd.DataFrame:
    selected = metrics[
        metrics.metric.isin(primary_metrics)
        & metrics.condition.isin(["healthy", "perturbed"])
        & metrics.perturbation.isin(
            ["none", "reduced_inhibition", "neural_noise", "combined_inhibition_noise"]
        )
    ].copy()
    healthy = selected[selected.condition == "healthy"][
        ["seed", "delay_ms", "metric", "value"]
    ].rename(columns={"value": "none"})
    perturbed = selected[selected.condition == "perturbed"]
    pivot = perturbed.pivot_table(
        index=["seed", "delay_ms", "severity", "metric"],
        columns="perturbation",
        values="value",
        aggfunc="first",
    ).reset_index()
    pivot = pivot.merge(healthy, on=["seed", "delay_ms", "metric"], how="inner")
    required = {"reduced_inhibition", "neural_noise", "combined_inhibition_noise"}
    if not required.issubset(pivot.columns):
        return pd.DataFrame()
    pivot = pivot[pivot.severity > 0].dropna(subset=[*required, "none"])
    pivot["interaction"] = (
        pivot.combined_inhibition_noise
        - pivot.reduced_inhibition
        - pivot.neural_noise
        + pivot["none"]
    )
    rows = []
    for keys, group in pivot.groupby(["severity", "delay_ms", "metric"]):
        rows.append(
            {
                **dict(zip(["severity", "delay_ms", "metric"], keys, strict=True)),
                **_difference_summary(group.interaction.to_numpy(dtype=float), alpha),
            }
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_holm"] = holm_adjust(result.p_value.to_numpy(dtype=float))
        result["significant_holm"] = result.p_holm < alpha
    return result


def analyze_experiment(
    metrics: pd.DataFrame,
    primary_metrics: tuple[str, ...],
    alpha: float = 0.05,
) -> dict[str, pd.DataFrame]:
    return {
        "aggregate_metrics": aggregate_metrics(metrics, alpha),
        "paired_effects": paired_effects(metrics, primary_metrics, alpha),
        "interaction_tests": interaction_tests(metrics, primary_metrics, alpha),
    }
