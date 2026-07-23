from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ExperimentConfig


def _percentage(value: float) -> str:
    return "not available" if pd.isna(value) else f"{value:.1%}"


def generate_research_report(
    run_path: Path,
    config: ExperimentConfig,
    metrics: pd.DataFrame,
    paired: pd.DataFrame,
) -> Path:
    healthy = metrics[(metrics.condition == "healthy") & (metrics.metric == "accuracy")]
    healthy_summary = healthy.groupby("delay_ms").value.agg(["mean", "min", "max"])
    highest = max(config.perturbations.severities)
    severe = metrics[
        (metrics.condition == "perturbed")
        & (metrics.metric == "accuracy")
        & (metrics.severity == highest)
    ]

    lines = [
        f"# NeuroCircuit-AI Research Report: {config.experiment_name}",
        "",
        "## Scope",
        "",
        "This report describes a computational circuit experiment. It does not model an individual, "
        "establish a biological cause of schizophrenia, or support diagnosis or treatment decisions.",
        "",
        "## Design",
        "",
        f"- Independent trained networks: {len(config.seeds)}",
        f"- Training delay: {config.task.delay_ms} ms",
        f"- Evaluation delays: {', '.join(map(str, config.evaluation.delay_sweep_ms))} ms",
        f"- Trials per network and condition: {config.evaluation.trials}",
        f"- Perturbation severities: {', '.join(map(str, config.perturbations.severities))}",
        f"- Primary metrics: {', '.join(config.statistics.primary_metrics)}",
        "",
        "The healthy E/I circuit was trained first and frozen before acute perturbation. All "
        "condition comparisons reuse deterministic evaluation trials within each seed.",
        "",
        "## Healthy reference performance",
        "",
        "| Delay (ms) | Mean accuracy | Minimum | Maximum |",
        "|---:|---:|---:|---:|",
    ]
    for delay, row in healthy_summary.iterrows():
        lines.append(
            f"| {int(delay)} | {_percentage(row['mean'])} | {_percentage(row['min'])} | {_percentage(row['max'])} |"
        )
    lines.extend(
        [
            "",
            f"## Accuracy at severity {highest:g}",
            "",
            "| Perturbation | Delay (ms) | Mean accuracy |",
            "|---|---:|---:|",
        ]
    )
    for (kind, delay), group in severe.groupby(["perturbation", "delay_ms"]):
        lines.append(f"| {kind} | {int(delay)} | {_percentage(group.value.mean())} |")

    lines.extend(["", "## Seed-level inference", ""])
    if len(config.seeds) < 2 or paired.empty:
        lines.append(
            "Inferential tests were not interpreted because fewer than two independent networks "
            "were available. Trial-level confidence intervals are descriptive and do not replace "
            "network-level replication."
        )
    else:
        significant = paired[paired.significant_holm == True]  # noqa: E712
        lines.append(
            f"Paired seed-level tests used Holm correction at alpha={config.statistics.alpha:g}. "
            f"{len(significant)} of {len(paired)} planned contrasts met the corrected threshold."
        )

    lines.extend(
        [
            "",
            "## Evidence integration",
            "",
            "The advanced measurements were motivated by two supplied reviews: Baydili et al. "
            "(Diagnostics, 2025, DOI 10.3390/diagnostics15040434) emphasizes explainability, "
            "external validation, diverse data, and ethical governance; Di Stefano et al. "
            "(Brain Sciences, 2024, DOI 10.3390/brainsci14121196) emphasizes working-memory "
            "activation, functional dysconnectivity, network-level analysis, heterogeneity, and "
            "large-scale validation. These papers motivate measurements and controls; they do not "
            "validate this synthetic RNN as a clinical model.",
            "",
            "## Limitations",
            "",
            "- Synthetic trials are not patient observations or neuroimaging data.",
            "- Hidden-unit correlation is a computational functional-connectivity analogue, not BOLD fMRI.",
            "- Mechanistic labels describe exact parameter operations before biological analogies.",
            "- Confirmatory conclusions require the preregistered multi-seed configuration and external evidence.",
            "- Rescue experiments reverse computational perturbations and must not be interpreted as drug response.",
            "",
            "## Reproducibility artifacts",
            "",
            "The run directory contains the frozen configuration, environment manifest, checkpoints, "
            "training history, long-format metrics, aggregate statistics, paired effects, interaction "
            "tests, and this generated report.",
            "",
        ]
    )
    output = run_path / "research_report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output

