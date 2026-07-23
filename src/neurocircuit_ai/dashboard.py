from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml


def _outputs_arg() -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--outputs", default="outputs")
    args, _ = parser.parse_known_args()
    return Path(args.outputs)


@st.cache_data
def load_runs(root: str) -> list[dict]:
    runs = []
    for manifest_path in sorted(Path(root).glob("*/manifest.json"), reverse=True):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metrics_path = manifest_path.parent / "metrics.csv"
        if metrics_path.exists():
            runs.append({"path": manifest_path.parent, "manifest": manifest})
    return runs


def load_run(run_path: Path):
    metrics = pd.read_csv(run_path / "metrics.csv")
    history_path = run_path / "training_history.csv"
    history = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
    config = yaml.safe_load((run_path / "config.yaml").read_text(encoding="utf-8"))
    if "delay_ms" not in metrics:
        metrics["delay_ms"] = config["task"]["delay_ms"]
    if "architecture" not in metrics:
        metrics["architecture"] = "ei_rnn"
    return metrics, history, config


st.set_page_config(page_title="NeuroCircuit-AI", page_icon="🧠", layout="wide")
st.title("NeuroCircuit-AI")
st.caption("Controlled circuit perturbation and mechanism-level rescue experiments")
st.warning(
    "Research simulation only. This platform does not model a person, diagnose schizophrenia, "
    "or provide treatment or medication guidance.",
    icon="⚠️",
)

root = _outputs_arg()
runs = load_runs(str(root))
if not runs:
    st.info(
        f"No completed result registry was found in `{root}`. Run "
        "`neurocircuit run --config configs/quickstart.yaml` first."
    )
    st.stop()

labels = [item["manifest"]["run_id"] for item in runs]
selected_label = st.sidebar.selectbox("Experiment registry", labels)
selected = next(item for item in runs if item["manifest"]["run_id"] == selected_label)
metrics, history, config = load_run(selected["path"])
page = st.sidebar.radio(
    "Page",
    [
        "Project overview",
        "Healthy circuit",
        "Perturbation laboratory",
        "Neural dynamics",
        "Virtual rescue",
        "Statistics",
        "Evidence & protocol",
        "Registry",
    ],
)

if page == "Project overview":
    st.header("A narrow, testable computational model")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            """
            The model learns a delayed match-to-sample task. A categorical cue must persist
            through a delay and an optional distractor before the circuit compares it with a probe.
            Post-training experiments alter one explicit computational property at a time.

            **Reference circuit → controlled perturbation → behavioral and dynamical measurement → bounded rescue**
            """
        )
    with right:
        st.metric("Seeds completed", metrics["seed"].nunique())
        st.metric("Registered measurements", f"{len(metrics):,}")
        st.metric("Hidden units", config["model"]["hidden_units"])
    st.subheader("Interpretation boundaries")
    st.markdown(
        "The E/I split and perturbation labels are mechanistic analogies. Units are not literal human "
        "neurons, parameters are not neurotransmitter concentrations, and a successful perturbation "
        "does not establish a biological cause of schizophrenia."
    )
    st.subheader("Advanced study design")
    st.markdown(
        "The registered workflow evaluates delay generalization, matched controls, combined "
        "perturbations, trial-level calibration, hidden-state functional connectivity, bounded "
        "rescue, and seed-level inference with family-wise error correction."
    )

elif page == "Healthy circuit":
    st.header("Healthy reference circuit")
    healthy = metrics[(metrics.condition == "healthy") & (metrics.metric == "accuracy")]
    cols = st.columns(3)
    cols[0].metric("Mean held-out accuracy", f"{healthy.value.mean():.1%}")
    cols[1].metric("Minimum seed accuracy", f"{healthy.value.min():.1%}")
    cols[2].metric("Seeds", healthy.seed.nunique())
    delay_figure = px.line(
        healthy,
        x="delay_ms",
        y="value",
        color="seed",
        markers=True,
        title="Healthy accuracy across memory delays",
    )
    st.plotly_chart(delay_figure, use_container_width=True)
    baselines = metrics[(metrics.condition == "baseline") & (metrics.metric == "accuracy")]
    if not baselines.empty:
        comparison = pd.concat([healthy.assign(architecture="ei_rnn"), baselines])
        baseline_figure = px.box(
            comparison,
            x="architecture",
            y="value",
            color="architecture",
            facet_col="delay_ms",
            points="all",
            title="E/I circuit versus gated behavioral baselines",
        )
        st.plotly_chart(baseline_figure, use_container_width=True)
    if not history.empty:
        figure = px.line(
            history,
            x="epoch",
            y="validation_accuracy",
            color="seed",
            title="Validation accuracy across training",
        )
        st.plotly_chart(figure, use_container_width=True)
        loss = px.line(history, x="epoch", y="loss", color="seed", title="Training objective")
        st.plotly_chart(loss, use_container_width=True)

elif page == "Perturbation laboratory":
    st.header("Perturbation severity sweeps")
    available_kinds = sorted(metrics[metrics.condition == "perturbed"].perturbation.unique())
    kind = st.selectbox("Mechanism", available_kinds)
    delay_ms = st.selectbox("Evaluation delay (ms)", sorted(metrics.delay_ms.unique()))
    metric = st.selectbox(
        "Outcome",
        ["accuracy", "distractor_cost", "target_decoding", "state_drift", "response_variance"],
    )
    selected_metrics = metrics[
        (metrics.condition == "perturbed")
        & (metrics.perturbation == kind)
        & (metrics.delay_ms == delay_ms)
        & (metrics.metric == metric)
    ]
    figure = px.line(
        selected_metrics,
        x="severity",
        y="value",
        color="seed",
        markers=True,
        title=f"{metric.replace('_', ' ').title()} under {kind.replace('_', ' ')}",
    )
    st.plotly_chart(figure, use_container_width=True)
    st.dataframe(selected_metrics, use_container_width=True, hide_index=True)

elif page == "Neural dynamics":
    st.header("Internal circuit measurements")
    dynamics = metrics[
        metrics.metric.isin(
            ["excitatory_activity", "inhibitory_activity", "target_decoding", "state_drift"]
            + [
                "functional_connectivity_strength",
                "functional_connectivity_segregation",
                "effective_dimensionality",
                "lag1_state_autocorrelation",
                "effective_spectral_radius",
                "cue_representation_separation",
            ]
        )
        & metrics.condition.isin(["healthy", "perturbed"])
    ].copy()
    dynamics["label"] = dynamics["perturbation"] + " / " + dynamics["severity"].astype(str)
    metric = st.selectbox("Measurement", sorted(dynamics.metric.unique()))
    figure = px.box(
        dynamics[dynamics.metric == metric],
        x="label",
        y="value",
        color="condition",
        points="all",
        title=metric.replace("_", " ").title(),
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "Target decoding is a held-out linear readout of cue identity during the post-distractor delay. "
        "State drift is the mean hidden-state displacement across the memory period."
    )

elif page == "Virtual rescue":
    st.header("Mechanism-matched bounded rescue")
    kind = st.selectbox("Perturbed mechanism", sorted(metrics[metrics.condition == "rescue"].perturbation.unique()))
    delay_ms = st.selectbox("Evaluation delay (ms)", sorted(metrics.delay_ms.unique()))
    rescue = metrics[
        (metrics.condition == "rescue")
        & (metrics.perturbation == kind)
        & (metrics.delay_ms == delay_ms)
        & (metrics.metric.isin(["accuracy", "recovery_index"]))
    ]
    figure = px.line(
        rescue,
        x="rescue_fraction",
        y="value",
        color="metric",
        facet_row="seed" if rescue.seed.nunique() > 1 else None,
        markers=True,
        title="Recovery across bounded compensation",
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "A rescue fraction of 1 computationally removes the selected perturbation. This is a "
        "mechanism-level sensitivity analysis, not a medication simulation."
    )

elif page == "Statistics":
    st.header("Seed-level statistical analysis")
    paired_path = selected["path"] / "paired_effects.csv"
    interaction_path = selected["path"] / "interaction_tests.csv"
    if not paired_path.exists():
        st.info("This registry predates the advanced statistical pipeline.")
    else:
        paired = pd.read_csv(paired_path)
        st.caption(
            "Networks—not trials—are the independent replication units. P-values are Holm "
            "corrected within metric families. Runs with one seed are descriptive only."
        )
        if paired.empty or paired.n_networks.max() < 2:
            st.warning("At least two networks are required for inferential statistics.")
        else:
            metric = st.selectbox("Primary outcome", sorted(paired.metric.unique()))
            delay_ms = st.selectbox("Evaluation delay (ms)", sorted(paired.delay_ms.unique()))
            subset = paired[(paired.metric == metric) & (paired.delay_ms == delay_ms)]
            figure = px.line(
                subset,
                x="severity",
                y="mean_difference",
                color="perturbation",
                markers=True,
                title="Paired change from the healthy circuit",
            )
            st.plotly_chart(figure, use_container_width=True)
            st.dataframe(subset, use_container_width=True, hide_index=True)
        if interaction_path.exists():
            interactions = pd.read_csv(interaction_path)
            if not interactions.empty:
                with st.expander("Combined-perturbation interaction tests"):
                    st.dataframe(interactions, use_container_width=True, hide_index=True)

elif page == "Evidence & protocol":
    st.header("Evidence-linked research protocol")
    st.markdown(
        """
        **Baydili, Tasci & Tasci (Diagnostics, 2025; DOI 10.3390/diagnostics15040434)**

        Motivates explainable outputs, reproducible open workflows, diverse external validation,
        uncertainty reporting, and explicit privacy, bias, and ethics controls.

        **Di Stefano et al. (Brain Sciences, 2024; DOI 10.3390/brainsci14121196)**

        Motivates working-memory challenge conditions, network dysconnectivity measurements,
        temporal models, whole-network analysis, heterogeneity checks, and multi-site validation.

        The current project uses synthetic cognitive trials only. Hidden-state correlation is a
        computational connectivity analogue—not fMRI BOLD—and the papers do not validate this
        model for clinical diagnosis or treatment selection.
        """
    )
    st.subheader("Confirmatory gate")
    st.markdown(
        "Use at least ten independently trained networks, freeze hypotheses and primary metrics, "
        "retain negative results, correct related tests, and externally compare only qualitative "
        "signatures before making mechanistic claims."
    )

else:
    st.header("Experiment registry")
    st.json(selected["manifest"])
    with st.expander("Frozen configuration", expanded=True):
        st.code(yaml.safe_dump(config, sort_keys=False), language="yaml")
    st.download_button(
        "Download long-format metrics CSV",
        data=(selected["path"] / "metrics.csv").read_bytes(),
        file_name=f"{selected_label}-metrics.csv",
        mime="text/csv",
    )
    report_path = selected["path"] / "research_report.md"
    if report_path.exists():
        st.download_button(
            "Download generated research report",
            data=report_path.read_bytes(),
            file_name=f"{selected_label}-research-report.md",
            mime="text/markdown",
        )
