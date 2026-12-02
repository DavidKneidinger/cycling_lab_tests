"""Page 1 — Statistical Foundations: Estimators, Linear Regression & Confidence Intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.foundations import (
    CONFIDENCE_LEVELS,
    repeat_mean_experiments,
    simulate_linear_fit,
    simulate_mean_experiment,
    simulate_repeated_line_fits,
    student_t_reference_table,
)
from core.plotting_foundations import (
    plot_extrapolation_curvature_mpl,
    plot_linear_fit_mpl,
    plot_linear_fit_plotly,
    plot_mean_caterpillar_mpl,
    plot_mean_caterpillar_plotly,
    plot_mean_single_plotly,
    plot_sample_size_comparison_mpl,
)
from views._ui import render_export_buttons, render_page_header

render_page_header(
    module_badge="MODULE 0 — STATISTICAL FOUNDATIONS",
    title="Estimators, Linear Regression & Confidence Intervals",
    subtitle=(
        "Before touching physiology, see why every test result is a **noisy estimator**, what a **95% confidence "
        "interval** actually promises, and why fitting a straight line to 3–5 points yields huge uncertainty."
    ),
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

if "found_seed" not in st.session_state:
    st.session_state["found_seed"] = 42
if "found_cat_seed" not in st.session_state:
    st.session_state["found_cat_seed"] = 100
if "found_lin_n" not in st.session_state:
    st.session_state["found_lin_n"] = 4

st.sidebar.header("Foundations Controls")

conf_label = st.sidebar.selectbox(
    "Confidence Level",
    options=list(CONFIDENCE_LEVELS.keys()),
    index=2,  # 95%
    key="found_conf_label",
)
conf_level = CONFIDENCE_LEVELS[conf_label]

col_s, col_b = st.sidebar.columns([1.15, 1.0])
seed_val = int(
    col_s.number_input(
        "Random Seed",
        min_value=0,
        max_value=999_999,
        value=int(st.session_state["found_seed"]),
        step=1,
        key="found_seed_input",
    )
)
st.session_state["found_seed"] = seed_val
if col_b.button("Draw New Sample", width="stretch", key="found_new_draw"):
    st.session_state["found_seed"] = int(st.session_state["found_seed"]) + 1
    st.rerun()

# ---------------------------------------------------------------------------
# 3 Progressive Stages
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(
    [
        "Stage 1: The Mean as an Estimator",
        "Stage 2: Fitting a Straight Line to N Points",
        "Stage 3: Extrapolation & Curvature (Bridge to Step Tests)",
    ]
)

# ---------------------------------------------------------------------------
# STAGE 1: The Mean as an Estimator
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Stage 1: A Sample Mean Is an Estimator, Not the True Value")
    st.markdown(
        "Imagine measuring a single true physiological value $\\mu_{\\text{true}}$ (e.g., true blood lactate at a "
        "steady wattage) $N$ times with independent Gaussian measurement noise $\\sigma$."
    )

    c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.0, 1.1])
    mu_true = c1.slider("True Value μ_true", 0.5, 5.0, 2.0, 0.1, key="m0_mu")
    n_mean = c2.slider("Sample Size N", 2, 30, 4, 1, key="m0_n")
    sigma_mean = c3.slider("Measurement Noise σ", 0.05, 0.50, 0.20, 0.01, key="m0_sigma")
    show_true_mean = c4.checkbox("Reveal true value μ_true", value=True, key="m0_reveal")

    est = simulate_mean_experiment(
        mu_true=mu_true,
        sigma=sigma_mean,
        n=n_mean,
        conf_level=conf_level,
        seed=int(st.session_state["found_seed"]),
    )

    st.plotly_chart(plot_mean_single_plotly(est, show_true=show_true_mean), width="stretch")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sample Mean x̄", f"{est.sample_mean:.3f}", f"Error: {est.sample_mean - est.mu_true:+.3f}" if show_true_mean else None)
    k2.metric(f"{conf_label} CI", f"[{est.ci_low:.2f}, {est.ci_high:.2f}]", f"±{est.ci_half_width:.2f}")
    k3.metric("Degrees of Freedom", f"{est.dof}", f"Student-t = {est.t_crit:.2f}")
    k4.metric("Captures True μ?", "Yes ✓" if est.captures_true else "Missed ✗" if show_true_mean else "Hidden")

    st.markdown("#### What a 95% Confidence Interval Actually Means (Caterpillar Plot)")
    r1, r2 = st.columns([1.4, 1.0])
    n_repeats = r1.slider("Number of Repeated Experiments", 20, 100, 50, 5, key="m0_nrep")
    if r2.button(f"Repeat experiment {n_repeats} times", width="stretch", key="m0_repeat_btn"):
        st.session_state["found_cat_seed"] = int(st.session_state["found_cat_seed"]) + 1

    cat = repeat_mean_experiments(
        mu_true=mu_true,
        sigma=sigma_mean,
        n=n_mean,
        n_repeats=n_repeats,
        conf_level=conf_level,
        seed=int(st.session_state["found_cat_seed"]),
    )

    st.plotly_chart(plot_mean_caterpillar_plotly(cat), width="stretch")

    st.success(
        f"**{cat.n_captured} of {cat.n_repeats} intervals ({cat.coverage_rate * 100:.0f}%) captured the true value "
        f"μ = {mu_true:.2f}** — a {conf_label} CI does **NOT** mean the true value sits at the middle of your one "
        "test; it describes how reliably the procedure captures the truth across repeated tests."
    )
    st.caption(
        "Statistical note: The exact Student-t interval $\\bar{x} \\pm t_{1-\\alpha/2,\\,N-1}\\,s/\\sqrt{N}$ assumes "
        "independent Gaussian measurement noise with no systematic bias."
    )

    render_export_buttons(
        lambda: plot_mean_caterpillar_mpl(cat),
        stem="fig_foundations_caterpillar",
        key_prefix="exp_m0_s1",
    )

# ---------------------------------------------------------------------------
# STAGE 2: Fitting a Straight Line to N Points
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Stage 2: Why Fitting a Straight Line to 3–5 Points Explodes Uncertainty")
    st.markdown(
        "Fitting a line $y = m x + b$ costs **2 parameters**, leaving only $\\text{dof} = N - 2$ degrees of freedom. "
        "With just $N = 3$ or $N = 4$ points (common in one branch of a step test!), the Student-$t$ multiplier "
        "skyrockets and the fitted slope tilts wildly from test to test."
    )

    # Quick preset buttons for N
    st.caption("Quick Sample-Size Presets:")
    p1, p2, p3, p4, _ = st.columns([0.8, 0.8, 0.8, 0.8, 2.0])
    if p1.button("N = 3", width="stretch", key="preset_n3"):
        st.session_state["found_lin_n"] = 3
    if p2.button("N = 4", width="stretch", key="preset_n4"):
        st.session_state["found_lin_n"] = 4
    if p3.button("N = 10", width="stretch", key="preset_n10"):
        st.session_state["found_lin_n"] = 10
    if p4.button("N = 25", width="stretch", key="preset_n25"):
        st.session_state["found_lin_n"] = 25

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 1.2])
    n_pts = c1.slider("Number of Points N", 3, 30, int(st.session_state["found_lin_n"]), 1, key="m0_lin_n_slider")
    st.session_state["found_lin_n"] = n_pts
    sigma_lin = c2.slider("Gaussian Noise σ", 0.05, 1.50, 0.50, 0.05, key="m0_lin_sigma")
    show_true_lin = c3.checkbox("Reveal true line", value=True, key="m0_lin_reveal")
    show_rep_fan = c4.checkbox("Overlay 40 repeated fits (same true line, new noise)", value=True, key="m0_lin_fan")

    m_true_val, b_true_val = 0.5, 1.0
    lin_fit = simulate_linear_fit(
        n=n_pts,
        m_true=m_true_val,
        b_true=b_true_val,
        sigma=sigma_lin,
        x_min=0.0,
        x_max=10.0,
        curvature=0.0,
        conf_level=conf_level,
        seed=int(st.session_state["found_seed"]),
    )
    rep_fits = (
        simulate_repeated_line_fits(
            n=n_pts,
            n_repeats=40,
            m_true=m_true_val,
            b_true=b_true_val,
            sigma=sigma_lin,
            x_min=0.0,
            x_max=10.0,
            curvature=0.0,
            conf_level=conf_level,
            seed=int(st.session_state["found_seed"]) + 500,
        )
        if show_rep_fan
        else None
    )

    st.plotly_chart(
        plot_linear_fit_plotly(lin_fit, show_true=show_true_lin, repeated=rep_fits),
        width="stretch",
    )

    # Live readout table
    m_half = lin_fit.t_crit * lin_fit.se_slope
    b_half = lin_fit.t_crit * lin_fit.se_intercept
    readout_df = pd.DataFrame(
        [
            {
                "Parameter": "Slope (m)",
                "True Value": f"{m_true_val:.3f}",
                "OLS Estimate": f"{lin_fit.slope:.3f}",
                f"± {conf_label} Margin": f"±{m_half:.3f}",
                f"{conf_label} Interval": f"[{lin_fit.slope_ci[0]:.3f}, {lin_fit.slope_ci[1]:.3f}]",
            },
            {
                "Parameter": "Intercept (b)",
                "True Value": f"{b_true_val:.3f}",
                "OLS Estimate": f"{lin_fit.intercept:.3f}",
                f"± {conf_label} Margin": f"±{b_half:.3f}",
                f"{conf_label} Interval": f"[{lin_fit.intercept_ci[0]:.3f}, {lin_fit.intercept_ci[1]:.3f}]",
            },
        ]
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Points (N)", f"{lin_fit.n}")
    m2.metric("Degrees of Freedom (N − 2)", f"{lin_fit.dof}")
    m3.metric("Student-t Multiplier", f"{lin_fit.t_crit:.2f}")
    m4.metric("Residual SE (s_e)", f"{lin_fit.s_e:.2f}", f"True σ = {sigma_lin:.2f}")
    st.dataframe(readout_df, width="stretch", hide_index=True)

    with st.expander("Small-Sample Penalty: Why Student-t Explodes at N = 3 and N = 4", expanded=False):
        t_df = pd.DataFrame(student_t_reference_table(conf_level=conf_level))
        t_df.columns = ["Points (N)", "dof (N − 2)", f"Student-t ({conf_label})", "Multiplier vs. Normal z"]
        st.dataframe(t_df.style.format({"Student-t (" + conf_label + ")": "{:.2f}", "Multiplier vs. Normal z": "{:.2f}×"}), width="stretch", hide_index=True)

    c_e1, c_e2 = st.columns(2)
    with c_e1:
        render_export_buttons(
            lambda: plot_linear_fit_mpl(lin_fit, show_true=show_true_lin, repeated=rep_fits),
            stem=f"fig_foundations_linear_N{n_pts}",
            key_prefix="exp_m0_s2a",
        )
    with c_e2:
        render_export_buttons(
            lambda: plot_sample_size_comparison_mpl(
                simulate_linear_fit(n=4, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"])),
                simulate_repeated_line_fits(n=4, n_repeats=40, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"]) + 500),
                simulate_linear_fit(n=25, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"])),
                simulate_repeated_line_fits(n=25, n_repeats=40, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"]) + 500),
            ),
            stem="fig_foundations_N4_vs_N25",
            key_prefix="exp_m0_s2b",
        )

# ---------------------------------------------------------------------------
# STAGE 3: Extrapolation & Curvature (Bridge to Step Tests)
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Stage 3: Why Extrapolation & Hidden Curvature Break Linear Fits")
    st.markdown(
        "In a cycling step test, two straight lines are forced onto a **gently curved** physiological response "
        "and often intersect near—or beyond—the edge of their fit windows. Toggle both effects below to see "
        "how confidence bands flare outward and residual error inflates."
    )

    c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.2, 1.2])
    n_s3 = c1.slider("Sampled Points N", 3, 20, 6, 1, key="m0_s3_n")
    sigma_s3 = c2.slider("Noise σ", 0.05, 1.20, 0.40, 0.05, key="m0_s3_sigma")
    extrap_span = c3.slider("Extrapolate Beyond x = 10 (+Δx)", 0.0, 6.0, 4.0, 0.5, key="m0_s3_extrap")
    curvature = c4.slider("Hidden Quadratic Curvature (k)", 0.0, 0.12, 0.05, 0.005, key="m0_s3_curv")

    fit_s3 = simulate_linear_fit(
        n=n_s3,
        m_true=0.5,
        b_true=1.0,
        sigma=sigma_s3,
        x_min=0.0,
        x_max=10.0,
        curvature=curvature,
        conf_level=conf_level,
        seed=int(st.session_state["found_seed"]),
    )

    x_plot_max = 10.0 + extrap_span
    st.plotly_chart(
        plot_linear_fit_plotly(
            fit_s3,
            x_plot_min=0.0,
            x_plot_max=x_plot_max,
            show_true=True,
            title=f"Extrapolation Flare (+{extrap_span:.1f}) & Hidden Curvature (k = {curvature:.3f})",
        ),
        width="stretch",
    )

    # Compute exact band half-widths at midpoint, edge, and extrapolated endpoint
    _, lo_mid, hi_mid = fit_s3.confidence_band(np.array([5.0]))
    _, lo_edge, hi_edge = fit_s3.confidence_band(np.array([10.0]))
    _, lo_ext, hi_ext = fit_s3.confidence_band(np.array([x_plot_max]))

    hw_mid = 0.5 * float(hi_mid[0] - lo_mid[0])
    hw_edge = 0.5 * float(hi_edge[0] - lo_edge[0])
    hw_ext = 0.5 * float(hi_ext[0] - lo_ext[0])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Band Half-Width at Midpoint (x=5)", f"±{hw_mid:.2f}")
    k2.metric("Band Half-Width at Edge (x=10)", f"±{hw_edge:.2f}", f"{hw_edge / max(hw_mid, 1e-9):.1f}× midpoint")
    k3.metric(f"Band Half-Width at x={x_plot_max:.1f}", f"±{hw_ext:.2f}", f"{hw_ext / max(hw_mid, 1e-9):.1f}× midpoint")
    k4.metric("Residual SE (s_e) vs True σ", f"{fit_s3.s_e:.2f} vs {sigma_s3:.2f}", f"{fit_s3.s_e / max(sigma_s3, 1e-9):.2f}× noise")

    st.info(
        "**Bridge to Lactate & Spiroergometry:** When you fit two straight lines to a curved lactate or V-Slope "
        "response, (1) curvature inflates the residuals, (2) changing which points enter each line systematically "
        "shifts the slope, and (3) extending each line toward the intersection multiplies uncertainty!"
    )

    render_export_buttons(
        lambda: plot_extrapolation_curvature_mpl(
            simulate_linear_fit(n=n_s3, sigma=sigma_s3, curvature=0.0, conf_level=conf_level, seed=int(st.session_state["found_seed"])),
            fit_s3,
            x_extrap_max=max(12.0, x_plot_max),
        ),
        stem="fig_foundations_extrapolation_curvature",
        key_prefix="exp_m0_s3",
    )
