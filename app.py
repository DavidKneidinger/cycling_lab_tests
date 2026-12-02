"""Module 1: Interactive Lactate Step-Test Uncertainty Explorer (5-Stage Streamlit App).

All simulation, fitting, covariance propagation, and plotting logic is imported
directly from `core/`—no mathematical formulas are duplicated in this UI.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core.fitting import (
    CovMode,
    FitMethod,
    IntervalMode,
    find_best_split,
    fit_piecewise_linear,
    run_lt2_monte_carlo,
    sweep_all_splits,
    valid_split_indices,
)
from core.generator import (
    ATHLETE_PRESETS,
    NOISE_PRESETS,
    PROTOCOL_PRESETS,
    AthleteProfile,
    NoiseModel,
    StepProtocol,
    simulate_step_test,
)
from core.lt1 import detect_all_lt1, run_lt1_monte_carlo, true_lt1_references
from core.plotting import (
    figure_to_bytes,
    plot_interval_comparison_mpl,
    plot_lt1_combined_mpl,
    plot_lt1_mc_plotly,
    plot_lt1_single_plotly,
    plot_lt2_monte_carlo_mpl,
    plot_lt2_monte_carlo_plotly,
    plot_piecewise_fit_mpl,
    plot_piecewise_fit_plotly,
    plot_split_sensitivity_mpl,
    plot_split_sensitivity_plotly,
    plot_step_test_mpl,
    plot_step_test_plotly,
)

st.set_page_config(
    page_title="Lactate Step-Test Uncertainty Explorer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_lt1_mc(
    athlete_dict: dict,
    protocol_dict: dict,
    noise_dict: dict,
    n_sim: int,
    seed: int,
    delta: float,
    fixed_level: float,
    step_rise: float,
):
    return run_lt1_monte_carlo(
        athlete=AthleteProfile(**athlete_dict),
        protocol=StepProtocol(**protocol_dict),
        noise=NoiseModel(**noise_dict),
        n_sim=n_sim,
        seed=seed,
        delta=delta,
        fixed_level=fixed_level,
        step_rise=step_rise,
    )


@st.cache_data(show_spinner=False)
def _cached_lt2_mc(
    athlete_dict: dict,
    protocol_dict: dict,
    noise_dict: dict,
    n_sim: int,
    seed: int,
    split_mode: str,
    split_idx: int | None,
    start_idx: int,
    method: str,
    cov_mode: str,
    interval_mode: str,
):
    return run_lt2_monte_carlo(
        athlete=AthleteProfile(**athlete_dict),
        protocol=StepProtocol(**protocol_dict),
        noise=NoiseModel(**noise_dict),
        n_sim=n_sim,
        seed=seed,
        split_mode=split_mode,  # type: ignore[arg-type]
        split_idx=split_idx,
        start_idx=start_idx,
        method=method,  # type: ignore[arg-type]
        cov_mode=cov_mode,  # type: ignore[arg-type]
        interval_mode=interval_mode,  # type: ignore[arg-type]
    )


def _render_export_buttons(fig_builder, stem: str, key_prefix: str) -> None:
    """Render clean PNG / SVG / PDF download buttons for any Matplotlib figure."""
    with st.expander("Export Slide-Ready Vector / High-DPI Figure", expanded=False):
        c1, c2, c3 = st.columns(3)
        fig = fig_builder()
        try:
            c1.download_button(
                "Download PNG (300 DPI)",
                data=figure_to_bytes(fig, fmt="png", dpi=300),
                file_name=f"{stem}.png",
                mime="image/png",
                key=f"{key_prefix}_png",
                width="stretch",
            )
            c2.download_button(
                "Download SVG (Vector)",
                data=figure_to_bytes(fig, fmt="svg"),
                file_name=f"{stem}.svg",
                mime="image/svg+xml",
                key=f"{key_prefix}_svg",
                width="stretch",
            )
            c3.download_button(
                "Download PDF (Vector)",
                data=figure_to_bytes(fig, fmt="pdf"),
                file_name=f"{stem}.pdf",
                mime="application/pdf",
                key=f"{key_prefix}_pdf",
                width="stretch",
            )
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------

st.sidebar.title("Step-Test Controls")

if "seed" not in st.session_state:
    st.session_state["seed"] = 42

preset_name = st.sidebar.selectbox(
    "Athlete Profile Preset",
    options=list(ATHLETE_PRESETS.keys()),
    index=0,
)
base_athlete = ATHLETE_PRESETS[preset_name]
base_protocol = PROTOCOL_PRESETS[preset_name]

with st.sidebar.expander("True Physiological Curve", expanded=False):
    dip_amp = st.slider(
        "Initial Lactate Dip Amplitude (mmol/L)",
        min_value=0.0,
        max_value=0.90,
        value=float(base_athlete.dip_amplitude),
        step=0.05,
        help="Set to 0.0 to remove the initial low-intensity dip.",
    )
    baseline_lac = st.slider(
        "Aerobic Baseline Floor (mmol/L)",
        min_value=0.40,
        max_value=1.40,
        value=float(base_athlete.baseline_lac),
        step=0.05,
    )
    rise_scale = st.slider(
        "Exponential Rise Scale (W)",
        min_value=35.0,
        max_value=75.0,
        value=float(base_athlete.rise_scale),
        step=1.0,
        help="Larger values produce a gentler curve; smaller values produce a sharper turnpoint.",
    )

athlete = AthleteProfile(
    name=base_athlete.name,
    baseline_lac=baseline_lac,
    dip_amplitude=dip_amp,
    dip_ref_power=base_athlete.dip_ref_power,
    dip_scale=base_athlete.dip_scale,
    rise_amplitude=base_athlete.rise_amplitude,
    rise_anchor_power=base_athlete.rise_anchor_power,
    rise_scale=rise_scale,
)

with st.sidebar.expander("Step-Test Protocol", expanded=False):
    start_power = st.number_input(
        "Start Power (W)",
        min_value=50.0,
        max_value=250.0,
        value=float(base_protocol.start_power),
        step=10.0,
    )
    step_size = st.slider(
        "Step Increment (W)",
        min_value=15.0,
        max_value=50.0,
        value=float(base_protocol.step_size),
        step=5.0,
    )
    n_steps = st.slider(
        "Number of Completed Stages",
        min_value=7,
        max_value=14,
        value=int(base_protocol.n_steps),
        step=1,
    )

protocol = StepProtocol(start_power=start_power, step_size=step_size, n_steps=n_steps)

noise_preset_name = st.sidebar.selectbox(
    "Measurement Noise Preset",
    options=list(NOISE_PRESETS.keys()),
    index=0,
)
base_noise = NOISE_PRESETS[noise_preset_name]

with st.sidebar.expander("Noise Model Details (σ_P & σ_L)", expanded=False):
    power_abs_sd = st.slider("Power Floor SD (W)", 0.5, 10.0, float(base_noise.power_abs_sd), 0.5)
    power_rel_cv_pct = st.slider("Power Meter CV (%)", 0.0, 4.0, float(base_noise.power_rel_cv * 100.0), 0.25)
    lac_abs_sd = st.slider("Lactate Floor SD (mmol/L)", 0.02, 0.40, float(base_noise.lac_abs_sd), 0.01)
    lac_rel_cv_pct = st.slider("Lactate Analyzer CV (%)", 0.0, 12.0, float(base_noise.lac_rel_cv * 100.0), 0.5)

noise = NoiseModel(
    power_abs_sd=power_abs_sd,
    power_rel_cv=power_rel_cv_pct / 100.0,
    lac_abs_sd=lac_abs_sd,
    lac_rel_cv=lac_rel_cv_pct / 100.0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Statistical Engine")

fit_method_label = st.sidebar.radio(
    "Regression Method",
    options=["ODR (Errors in Power & Lactate)", "WLS (Lactate Error Only)"],
    index=0,
)
fit_method: FitMethod = "odr" if fit_method_label.startswith("ODR") else "wls"

cov_mode_label = st.sidebar.radio(
    "Covariance Scaling",
    options=[
        "Lack-of-Fit Scaled: cov_beta × max(1, res_var)",
        "Pure Measurement: cov_beta",
    ],
    index=0,
    help="Lack-of-fit scaling accounts for curvature misfit without shrinking below analyzer noise on lucky draws.",
)
cov_mode: CovMode = "lack_of_fit" if cov_mode_label.startswith("Lack-of-Fit") else "measurement"

interval_label = st.sidebar.radio(
    "Uncertainty Interval",
    options=[
        "95% CI (Student-t / Welch–Satterthwaite)",
        "1σ (±1 SE)",
    ],
    index=0,
)
interval_mode: IntervalMode = "95ci" if interval_label.startswith("95%") else "1sigma"

st.sidebar.markdown("---")
col_seed, col_btn = st.sidebar.columns([1.2, 1.0])
seed_val = int(
    col_seed.number_input("Random Seed", min_value=0, max_value=999_999, value=int(st.session_state["seed"]), step=1)
)
st.session_state["seed"] = seed_val
if col_btn.button("New Draw", width="stretch"):
    st.session_state["seed"] = int(st.session_state["seed"]) + 1
    st.rerun()

# Simulate the active single step test once (Single Source of Truth)
data = simulate_step_test(athlete=athlete, protocol=protocol, noise=noise, seed=int(st.session_state["seed"]))

athlete_dict = {
    "name": athlete.name,
    "baseline_lac": athlete.baseline_lac,
    "dip_amplitude": athlete.dip_amplitude,
    "dip_ref_power": athlete.dip_ref_power,
    "dip_scale": athlete.dip_scale,
    "rise_amplitude": athlete.rise_amplitude,
    "rise_anchor_power": athlete.rise_anchor_power,
    "rise_scale": athlete.rise_scale,
}
protocol_dict = {
    "start_power": protocol.start_power,
    "step_size": protocol.step_size,
    "n_steps": protocol.n_steps,
    "step_duration_min": protocol.step_duration_min,
}
noise_dict = {
    "power_abs_sd": noise.power_abs_sd,
    "power_rel_cv": noise.power_rel_cv,
    "lac_abs_sd": noise.lac_abs_sd,
    "lac_rel_cv": noise.lac_rel_cv,
    "lac_floor": noise.lac_floor,
}

# ---------------------------------------------------------------------------
# Main Header & 5-Stage Tabs
# ---------------------------------------------------------------------------

st.title("Lactate Step-Test Uncertainty Explorer")
st.caption(
    "Module 1 — Demonstrating with full covariance propagation, Student-t small-sample inference, "
    "and Monte Carlo simulation why extracting LT1 & LT2 from cycling step tests yields wide uncertainty."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Stage 1: Curve & Noise Reality",
        "Stage 2: LT1 Fragility",
        "Stage 3: Piecewise LT2 & Error Propagation",
        "Stage 4: Cut-Point Sensitivity",
        "Stage 5: Monte Carlo Reality Check",
    ]
)

# ---------------------------------------------------------------------------
# STAGE 1: True Curve & Measurement Reality
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Stage 1: Smooth Physiology vs. Noisy Discrete Samples")
    st.markdown(
        "A real cyclist's blood lactate curve is **smooth and convex**—with an initial low-intensity dip—"
        "not two straight lines joined at a sharp corner. Yet a graded step test samples only a handful of "
        "discrete wattages with measurement noise on **both** power ($\\sigma_P$) and capillary lactate ($\\sigma_L$)."
    )

    c1, c2, c3 = st.columns([1.0, 1.0, 1.4])
    show_true_1 = c1.checkbox("Show True Smooth Curve", value=True, key="s1_true")
    show_err_1 = c2.checkbox("Show ±1σ Error Bars (P & L)", value=True, key="s1_err")
    n_ghosts = c3.slider("Overlay Simulated Repeats (Test-Retest Scatter)", 0, 15, 5, key="s1_ghosts")

    ghost_runs = (
        [
            simulate_step_test(athlete, protocol, noise, seed=int(st.session_state["seed"]) + 1000 + i)
            for i in range(n_ghosts)
        ]
        if n_ghosts > 0
        else None
    )

    fig_s1 = plot_step_test_plotly(
        data=data,
        athlete=athlete,
        protocol=protocol,
        show_true_curve=show_true_1,
        show_error_bars=show_err_1,
        ghost_runs=ghost_runs,
    )
    st.plotly_chart(fig_s1, width="stretch")

    p_min_dip, l_min_dip = athlete.true_minimum(protocol.min_power, protocol.max_power)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True Dip Minimum", f"{p_min_dip:.0f} W", f"{l_min_dip:.2f} mmol/L")
    m2.metric("Protocol Span", f"{protocol.min_power:.0f}–{protocol.max_power:.0f} W", f"{protocol.n_steps} × {protocol.step_size:.0f} W")
    m3.metric("Median Power SD (σ_P)", f"±{float(np.median(data.power_sd)):.1f} W")
    m4.metric("Median Lactate SD (σ_L)", f"±{float(np.median(data.lac_sd)):.2f} mmol/L")

    with st.expander("Inspect Stage-by-Stage Simulated Data", expanded=False):
        st.dataframe(data.to_dataframe().style.format("{:.2f}", subset=pd.IndexSlice[:, "Target Power (W)":"Lactate SD (mmol/L)"]), width="stretch")

    _render_export_buttons(
        lambda: plot_step_test_mpl(data, athlete, protocol, show_true_curve=show_true_1, show_error_bars=show_err_1, ghost_runs=ghost_runs),
        stem="fig1_step_test_reality",
        key_prefix="exp_s1",
    )

# ---------------------------------------------------------------------------
# STAGE 2: LT1 Fragility & Definition Wars
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Stage 2: LT1 Definition Disagreement & Horizontal Noise Amplification")
    st.markdown(
        "In the low-intensity flat/dipping zone, the slope $dL/dP$ is tiny (or negative). By error propagation, "
        "$\\Delta P \\approx \\Delta L / (dL/dP)$, so a tiny $\\pm 0.15\\text{ mmol/L}$ lactate error produces massive horizontal "
        "power jitter—and an initial dip systematically biases *Baseline + 0.5* above *Minimum + 0.5*."
    )

    c1, c2, c3, c4 = st.columns(4)
    lt1_delta = c1.slider("Delta Above Baseline/Min (mmol/L)", 0.2, 1.0, 0.5, 0.1)
    lt1_fixed = c2.slider("Fixed Threshold (mmol/L)", 1.5, 2.5, 2.0, 0.1)
    lt1_step_rise = c3.slider("First Step-Rise Cutoff (mmol/L)", 0.2, 0.8, 0.4, 0.05)
    lt1_n_sim = c4.slider("Monte Carlo Repeats (N)", 100, 1500, 500, 100, key="lt1_nsim")

    lt1_ests = detect_all_lt1(
        data.power_obs,
        data.lac_obs,
        delta=lt1_delta,
        fixed_level=lt1_fixed,
        step_rise=lt1_step_rise,
    )
    lt1_refs = true_lt1_references(
        athlete,
        protocol,
        delta=lt1_delta,
        fixed_level=lt1_fixed,
        step_rise=lt1_step_rise,
    )
    lt1_mc = _cached_lt1_mc(
        athlete_dict=athlete_dict,
        protocol_dict=protocol_dict,
        noise_dict=noise_dict,
        n_sim=lt1_n_sim,
        seed=int(st.session_state["seed"]),
        delta=lt1_delta,
        fixed_level=lt1_fixed,
        step_rise=lt1_step_rise,
    )

    st.plotly_chart(plot_lt1_single_plotly(data, athlete, protocol, lt1_ests), width="stretch")
    st.plotly_chart(plot_lt1_mc_plotly(lt1_mc), width="stretch")

    lt1_rows = []
    for method, st_mc in lt1_mc.results.items():
        est = lt1_ests[method]
        lt1_rows.append(
            {
                "LT1 Criterion": st_mc.label,
                "True Curve (W)": st_mc.true_continuous,
                "Noiseless Stages (W)": st_mc.noiseless_discrete,
                "Current Test (W)": est.power,
                "MC Median (W)": st_mc.median,
                "MC SD (W)": st_mc.sd,
                "MC 95% Range (W)": f"[{st_mc.ci_95_low:.1f}, {st_mc.ci_95_high:.1f}]" if st_mc.n_valid > 0 else "N/A",
                "95% Width (W)": st_mc.width_95,
                "Failed Draws": f"{st_mc.n_failed} / {st_mc.n_total}",
            }
        )
    st.dataframe(pd.DataFrame(lt1_rows), width="stretch", hide_index=True)

    _render_export_buttons(
        lambda: plot_lt1_combined_mpl(data, athlete, protocol, lt1_ests, lt1_mc),
        stem="fig2_lt1_instability",
        key_prefix="exp_s2",
    )

# ---------------------------------------------------------------------------
# STAGE 3: Piecewise Linear LT2 & Covariance-Propagated Uncertainty
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Stage 3: Piecewise Linear LT2 & Honest Full-Covariance Error Propagation")
    st.markdown(
        "Both lines are fitted in shared centered coordinates $u = x - x_0$ ($x_0 = \\bar{x}$) via "
        f"**{fit_method.upper()}**. The intersection uncertainty propagates the full $2\\times 2$ covariance "
        "matrix $\\Sigma_k$ of each line and applies Welch–Satterthwaite effective degrees of freedom $\\nu_{\\text{eff}}$."
    )

    max_start_idx = max(0, protocol.n_steps - 6)
    c1, c2, c3, c4 = st.columns([1.0, 1.3, 1.1, 1.0])
    start_idx = c1.slider(
        "Exclude Initial Stage(s)",
        min_value=0,
        max_value=min(2, max_start_idx),
        value=0,
        help="Optionally drop early dipping stages before fitting Line 1.",
    )
    splits_allowed = valid_split_indices(len(data.power_obs), start_idx=start_idx, min_points=3)
    auto_fit = find_best_split(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        start_idx=start_idx,
        method=fit_method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
    )
    use_auto = c2.checkbox("Auto-Cut (Minimize Total χ²)", value=True)
    if use_auto:
        selected_split = auto_fit.split_idx
        c3.info(f"Auto-Cut selected split **k = {selected_split}** ({auto_fit.line1.n_points} + {auto_fit.line2.n_points} pts)")
    else:
        selected_split = c3.select_slider(
            "Manual Split Index k",
            options=splits_allowed,
            value=auto_fit.split_idx,
        )
    show_true_3 = c4.checkbox("Overlay True Curve", value=True, key="s3_true")

    active_fit = fit_piecewise_linear(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        split_idx=selected_split,
        start_idx=start_idx,
        method=fit_method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
    )

    if not active_fit.valid:
        st.warning(
            f"Degenerate intersection detected (`{active_fit.status}`): "
            f"slope₁ = {active_fit.line1.slope:.5f}, slope₂ = {active_fit.line2.slope:.5f}."
        )

    st.plotly_chart(
        plot_piecewise_fit_plotly(data, active_fit, athlete=athlete, show_true_curve=show_true_3),
        width="stretch",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    if active_fit.valid:
        k1.metric("Estimated LT2", f"{active_fit.x_star:.1f} W", f"{active_fit.y_star:.2f} mmol/L")
        k2.metric(
            "Uncertainty Half-Width",
            f"±{active_fit.ci_half_width:.1f} W",
            f"Full width: {active_fit.ci_width:.1f} W",
        )
        k3.metric("Delta-Method SE(x*)", f"{active_fit.se_x_star:.1f} W")
        k4.metric("Welch–Satterthwaite ν_eff", f"{active_fit.dof_eff:.2f}", f"t_crit = {active_fit.t_crit:.2f}")
    else:
        k1.metric("Estimated LT2", "Degenerate")
        k2.metric("Status", active_fit.status)
    k5.metric("Reduced χ² (res_var)", f"L1: {active_fit.line1.res_var:.2f} | L2: {active_fit.line2.res_var:.2f}")

    # Side-by-side comparison of statistical assumptions on the exact same test & split
    st.markdown("#### Impact of Statistical Assumptions on the Exact Same Test & Split")
    fit_1s_meas = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=selected_split, start_idx=start_idx, method=fit_method,
        cov_mode="measurement", interval_mode="1sigma",
    )
    fit_95_meas = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=selected_split, start_idx=start_idx, method=fit_method,
        cov_mode="measurement", interval_mode="95ci",
    )
    fit_95_lof = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=selected_split, start_idx=start_idx, method=fit_method,
        cov_mode="lack_of_fit", interval_mode="95ci",
    )
    comp_df = pd.DataFrame(
        [
            {
                "Assumption": "Naive: ±1σ, Pure Measurement",
                "SE(x*) (W)": f"{fit_1s_meas.se_x_star:.1f}" if fit_1s_meas.valid else "—",
                "Multiplier": f"{fit_1s_meas.t_crit:.2f}" if fit_1s_meas.valid else "—",
                "Interval (W)": f"[{fit_1s_meas.ci_low:.1f}, {fit_1s_meas.ci_high:.1f}]" if fit_1s_meas.valid else "—",
                "Total Width (W)": f"{fit_1s_meas.ci_width:.1f}" if fit_1s_meas.valid else "—",
            },
            {
                "Assumption": "95% Student-t, Pure Measurement",
                "SE(x*) (W)": f"{fit_95_meas.se_x_star:.1f}" if fit_95_meas.valid else "—",
                "Multiplier": f"{fit_95_meas.t_crit:.2f}" if fit_95_meas.valid else "—",
                "Interval (W)": f"[{fit_95_meas.ci_low:.1f}, {fit_95_meas.ci_high:.1f}]" if fit_95_meas.valid else "—",
                "Total Width (W)": f"{fit_95_meas.ci_width:.1f}" if fit_95_meas.valid else "—",
            },
            {
                "Assumption": "Honest Default: 95% Student-t + Lack-of-Fit",
                "SE(x*) (W)": f"{fit_95_lof.se_x_star:.1f}" if fit_95_lof.valid else "—",
                "Multiplier": f"{fit_95_lof.t_crit:.2f}" if fit_95_lof.valid else "—",
                "Interval (W)": f"[{fit_95_lof.ci_low:.1f}, {fit_95_lof.ci_high:.1f}]" if fit_95_lof.valid else "—",
                "Total Width (W)": f"{fit_95_lof.ci_width:.1f}" if fit_95_lof.valid else "—",
            },
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        _render_export_buttons(
            lambda: plot_piecewise_fit_mpl(data, active_fit, athlete=athlete, show_true_curve=show_true_3),
            stem="fig3_lt2_piecewise_ci",
            key_prefix="exp_s3a",
        )
    with col_e2:
        _render_export_buttons(
            lambda: plot_interval_comparison_mpl(data, fit_1s_meas, fit_95_meas, fit_95_lof, athlete=athlete),
            stem="fig6_assumption_comparison",
            key_prefix="exp_s3b",
        )

# ---------------------------------------------------------------------------
# STAGE 4: Cut-Point Sensitivity ("Researcher Degrees of Freedom")
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Stage 4: Cut-Point Sensitivity & ODR vs. WLS Comparison")
    st.markdown(
        "Even on a **single fixed dataset**, moving the boundary between Line 1 and Line 2 by just one stage "
        "shifts the estimated LT2 by tens of Watts and dramatically changes the small-sample degrees of freedom."
    )

    all_splits = sweep_all_splits(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        start_idx=start_idx,
        method=fit_method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
    )
    valid_lt2s = [s.x_star for s in all_splits if s.valid and np.isfinite(s.x_star)]
    if len(valid_lt2s) >= 2:
        shift_span = max(valid_lt2s) - min(valid_lt2s)
        st.info(
            f"Across valid cut points on this single test, estimated LT2 spans **{min(valid_lt2s):.1f} W – {max(valid_lt2s):.1f} W** "
            f"(a **{shift_span:.1f} W** shift purely from researcher split choice!)."
        )

    st.plotly_chart(
        plot_split_sensitivity_plotly(all_splits, auto_fit.split_idx, data.power_obs),
        width="stretch",
    )

    split_table = []
    for s in all_splits:
        split_table.append(
            {
                "Split k": f"{s.split_idx} ★" if s.split_idx == auto_fit.split_idx else str(s.split_idx),
                "Points (L1 + L2)": f"{s.line1.n_points} + {s.line2.n_points}",
                "LT2 (W)": round(s.x_star, 1) if s.valid else np.nan,
                "Half-Width (W)": round(s.ci_half_width, 1) if s.valid else np.nan,
                "ν_eff": round(s.dof_eff, 2) if s.valid else np.nan,
                "res_var L1": round(s.line1.res_var, 2),
                "res_var L2": round(s.line2.res_var, 2),
                "Total χ²": round(s.total_sum_square, 2),
                "Status": s.status,
            }
        )
    st.dataframe(pd.DataFrame(split_table), width="stretch", hide_index=True)

    # ODR vs WLS direct comparison on the auto-cut split
    st.markdown("#### ODR (Errors in Power & Lactate) vs. WLS (Lactate Error Only)")
    fit_odr = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=auto_fit.split_idx, start_idx=start_idx, method="odr",
        cov_mode=cov_mode, interval_mode=interval_mode,
    )
    fit_wls = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=auto_fit.split_idx, start_idx=start_idx, method="wls",
        cov_mode=cov_mode, interval_mode=interval_mode,
    )
    c_odr, c_wls = st.columns(2)
    c_odr.metric(
        "ODR LT2 (accounts for σ_P & σ_L)",
        f"{fit_odr.x_star:.1f} ± {fit_odr.ci_half_width:.1f} W" if fit_odr.valid else fit_odr.status,
        f"SE = {fit_odr.se_x_star:.1f} W | ν_eff = {fit_odr.dof_eff:.2f}" if fit_odr.valid else None,
    )
    c_wls.metric(
        "WLS LT2 (ignores σ_P)",
        f"{fit_wls.x_star:.1f} ± {fit_wls.ci_half_width:.1f} W" if fit_wls.valid else fit_wls.status,
        f"SE = {fit_wls.se_x_star:.1f} W | ν_eff = {fit_wls.dof_eff:.2f}" if fit_wls.valid else None,
    )

    _render_export_buttons(
        lambda: plot_split_sensitivity_mpl(all_splits, auto_fit.split_idx, data.power_obs),
        stem="fig4_split_sensitivity",
        key_prefix="exp_s4",
    )

# ---------------------------------------------------------------------------
# STAGE 5: Monte Carlo Reality Check
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("Stage 5: Monte Carlo Reality Check & Degenerate Draw Audit")
    st.markdown(
        "Repeat the exact same athlete and protocol $N$ times under measurement noise. Compare **Fixed-Split** "
        "repeatability against **Auto-Cut per Draw** (which exposes hidden model-selection uncertainty when the "
        "optimal split index jumps between tests)."
    )

    c1, c2 = st.columns([1.2, 1.0])
    mc_n_sim = c1.slider("Number of Simulated Re-Tests (N)", 100, 1000, 400, 50, key="lt2_nsim")
    run_auto_cmp = c2.checkbox("Also Run Auto-Cut per Draw (Model-Selection Uncertainty)", value=True)

    with st.spinner("Running Monte Carlo simulations..."):
        mc_fixed = _cached_lt2_mc(
            athlete_dict=athlete_dict,
            protocol_dict=protocol_dict,
            noise_dict=noise_dict,
            n_sim=mc_n_sim,
            seed=int(st.session_state["seed"]),
            split_mode="fixed",
            split_idx=selected_split,
            start_idx=start_idx,
            method=fit_method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
        )
        mc_auto = (
            _cached_lt2_mc(
                athlete_dict=athlete_dict,
                protocol_dict=protocol_dict,
                noise_dict=noise_dict,
                n_sim=mc_n_sim,
                seed=int(st.session_state["seed"]),
                split_mode="auto",
                split_idx=None,
                start_idx=start_idx,
                method=fit_method,
                cov_mode=cov_mode,
                interval_mode=interval_mode,
            )
            if run_auto_cmp
            else None
        )

    st.plotly_chart(
        plot_lt2_monte_carlo_plotly(mc_fixed, mc_auto=mc_auto, single_fit=active_fit),
        width="stretch",
    )

    # Metrics summary
    mc_rows = []
    for label, res in [("Fixed Split (k=" + str(selected_split) + ")", mc_fixed)] + (
        [("Auto-Cut per Draw", mc_auto)] if mc_auto is not None else []
    ):
        pct_width = (res.width_95 / res.mean * 100.0) if (res.n_valid > 0 and res.mean > 0) else np.nan
        mc_rows.append(
            {
                "Mode": label,
                "Valid / Total": f"{res.n_valid} / {res.n_total}",
                "Degenerate (m₁≥m₂)": res.n_degenerate_slope,
                "Degenerate (Out-of-Range)": res.n_degenerate_out_of_range,
                "Fit Errors": res.n_degenerate_fit_error,
                "MC Mean (W)": round(res.mean, 1) if res.n_valid else np.nan,
                "MC SD (W)": round(res.sd, 1) if res.n_valid else np.nan,
                "Empirical 95% Range (W)": f"[{res.ci_95_low:.1f}, {res.ci_95_high:.1f}]" if res.n_valid else "—",
                "Empirical 95% Width (W)": f"{res.width_95:.1f} W ({pct_width:.1f}%)" if res.n_valid else "—",
                "Median Analytical CI Width (W)": round(res.median_analytical_ci_width, 1) if res.n_valid else np.nan,
            }
        )
    st.dataframe(pd.DataFrame(mc_rows), width="stretch", hide_index=True)

    if mc_auto is not None and mc_auto.split_counts:
        st.markdown("#### Auto-Cut Split Selection Frequency Across Simulated Re-Tests")
        freq_df = pd.DataFrame(
            [
                {"Split Index k": k, "Times Selected": cnt, "Share (%)": round(100.0 * cnt / mc_auto.n_valid, 1)}
                for k, cnt in sorted(mc_auto.split_counts.items())
            ]
        )
        st.dataframe(freq_df, width="stretch", hide_index=True)

    _render_export_buttons(
        lambda: plot_lt2_monte_carlo_mpl(mc_fixed, mc_auto=mc_auto, single_fit=active_fit),
        stem="fig5_lt2_monte_carlo",
        key_prefix="exp_s5",
    )
