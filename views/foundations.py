"""Page 1 — Statistical Foundations: Visual Linear Regression, Estimators & Steep Curvature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.foundations import (
    CONFIDENCE_LEVELS,
    repeat_mean_experiments,
    simulate_exponential_window_fit,
    simulate_linear_fit,
    simulate_mean_experiment,
    simulate_repeated_line_fits,
    student_t_reference_table,
)
from core.plotting_foundations import (
    plot_exponential_curvature_mpl,
    plot_exponential_curvature_plotly,
    plot_linear_fit_mpl,
    plot_linear_fit_plotly,
    plot_mean_caterpillar_mpl,
    plot_mean_caterpillar_plotly,
    plot_mean_single_plotly,
    plot_sample_size_comparison_mpl,
)
from views._ui import render_export_buttons, render_page_header, render_references_expander

render_page_header(
    module_badge="MODULE 0 — STATISTICAL FOUNDATIONS",
    title="Linear Regression, Estimators & Steep Curvature",
    subtitle=(
        "Before entering lactate and spiroergometry diagnostics, see directly how **small-sample linear regression** "
        "tilts from test to test, what a **95% confidence interval** actually promises, and why forcing a straight "
        "line onto a **steep LT2-like exponential curve** creates both bias and flaring uncertainty."
    ),
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

if "found_seed" not in st.session_state:
    st.session_state["found_seed"] = 42
if "found_cat_seed" not in st.session_state:
    st.session_state["found_cat_seed"] = 100
if "m0_lin_n_slider" not in st.session_state:
    st.session_state["m0_lin_n_slider"] = 4


def _set_lin_n(val: int) -> None:
    st.session_state["m0_lin_n_slider"] = val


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
# 3 Progressive Tabs (Exact v2 Order)
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(
    [
        "Tab 1: Fitting a Straight Line & Slope Uncertainty",
        "Tab 2: The Mean as an Estimator & 95% CI",
        "Tab 3: Extrapolation & Steep Exponential Curvature",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Fitting a Straight Line & Visual Slope Uncertainty
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Tab 1: Fitting a Straight Line & Visual Slope Uncertainty")
    st.markdown(
        "Fitting a straight line $y = m x + b$ estimates **2 coupled parameters**, leaving only "
        "$\\text{dof} = N - 2$ degrees of freedom. At **$N = 4$ points** (mirroring one segment of a 3-min cycling "
        "step test), the Student-$t$ multiplier jumps to **$t_{0.975,2} = 4.30$** (and **$12.71$** at $N = 3$), "
        "causing the fitted slope and confidence band to swing wildly from draw to draw."
    )

    st.caption("Quick Sample-Size Presets:")
    p1, p2, p3, p4, p5 = st.columns([0.75, 0.75, 0.75, 0.75, 1.3])
    p1.button("N = 3", width="stretch", key="preset_n3", on_click=_set_lin_n, args=(3,))
    p2.button("N = 4", width="stretch", key="preset_n4", on_click=_set_lin_n, args=(4,))
    p3.button("N = 10", width="stretch", key="preset_n10", on_click=_set_lin_n, args=(10,))
    p4.button("N = 25", width="stretch", key="preset_n25", on_click=_set_lin_n, args=(25,))
    if p5.button("Draw new sample", width="stretch", key="tab1_draw_new"):
        st.session_state["found_seed"] = int(st.session_state["found_seed"]) + 1
        st.rerun()

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 1.3])
    n_pts = c1.slider("Number of Points N", 3, 30, 4, 1, key="m0_lin_n_slider")
    sigma_lin = c2.slider("Gaussian Measurement Noise σ", 0.05, 1.50, 0.50, 0.05, key="m0_lin_sigma")
    show_true_lin = c3.checkbox("Reveal true line", value=True, key="m0_lin_reveal")
    show_rep_fan = c4.checkbox(
        "Overlay 40 repeated fits (same true line, new noise)", value=True, key="m0_lin_fan"
    )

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

    m_half = lin_fit.t_crit * lin_fit.se_slope
    b_half = lin_fit.t_crit * lin_fit.se_intercept
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Points (N)", f"{lin_fit.n}", f"dof = N − 2 = {lin_fit.dof}")
    m2.metric("Student-t Multiplier", f"{lin_fit.t_crit:.2f}", f"{conf_label} level")
    m3.metric("Slope m (± CI)", f"{lin_fit.slope:.3f} ± {m_half:.3f}", f"True m = {m_true_val:.2f}")
    m4.metric("Intercept b (± CI)", f"{lin_fit.intercept:.3f} ± {b_half:.3f}", f"True b = {b_true_val:.2f}")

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
    st.dataframe(readout_df, width="stretch", hide_index=True)

    with st.expander("Small-Sample Student-t Reference Table (dof = N − 2)", expanded=False):
        t_df = pd.DataFrame(student_t_reference_table(conf_level=conf_level))
        t_df.columns = ["Points (N)", "dof (N − 2)", f"Student-t ({conf_label})", "Multiplier vs. Normal z"]
        st.dataframe(
            t_df.style.format(
                {f"Student-t ({conf_label})": "{:.2f}", "Multiplier vs. Normal z": "{:.2f}×"}
            ),
            width="stretch",
            hide_index=True,
        )

    c_e1, c_e2 = st.columns(2)
    with c_e1:
        render_export_buttons(
            lambda: plot_linear_fit_mpl(lin_fit, show_true=show_true_lin, repeated=rep_fits),
            stem=f"fig_foundations_linear_N{n_pts}",
            key_prefix="exp_m0_t1a",
        )
    with c_e2:
        render_export_buttons(
            lambda: plot_sample_size_comparison_mpl(
                simulate_linear_fit(n=4, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"])),
                simulate_repeated_line_fits(
                    n=4, n_repeats=40, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"]) + 500
                ),
                simulate_linear_fit(n=25, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"])),
                simulate_repeated_line_fits(
                    n=25, n_repeats=40, sigma=sigma_lin, conf_level=conf_level, seed=int(st.session_state["found_seed"]) + 500
                ),
            ),
            stem="fig1_linear_fit_n4_vs_n25",
            key_prefix="exp_m0_t1b",
        )

    render_references_expander(
        explanation_md=(
            "In Ordinary Least Squares (OLS) regression under independent Gaussian measurement noise, the estimated "
            "slope $\\hat{m}$ and intercept $\\hat{b}$ are **coupled estimators** with non-zero off-diagonal covariance "
            "$\\text{Cov}(\\hat{m}, \\hat{b}) = -\\bar{x}\\,s_e^2 / S_{xx}$ whenever $\\bar{x} \\neq 0$. Pivoting the "
            "line steeper automatically pushes the intercept downward. Propagating the full $2\\times 2$ covariance "
            "matrix produces the exact hyperbolic confidence band for the mean regression line:\n\n"
            "$$\\hat{y}(x) \\pm t_{1-\\alpha/2,\\,N-2} \\cdot s_e \\sqrt{\\frac{1}{N} + \\frac{(x - \\bar{x})^2}{\\sum (x_i - \\bar{x})^2}}$$\n\n"
            "When $N$ is small (such as 3–5 steps in one segment of a lactate test), uncertainty explodes for **two** "
            "reasons simultaneously: fewer points give lower leverage precision ($1/N$ and $1/S_{xx}$ are larger), "
            "and estimating the residual standard error $s_e$ from only $N-2$ degrees of freedom forces heavier "
            "Student-$t$ tails ($t_{0.975,1} = 12.71$, $t_{0.975,2} = 4.30$ vs. $2.05$ at $N = 30$)."
        ),
        citations=[
            "Working, H., & Hotelling, H. (1929). Applications of the theory of error to the interpretation of trends. *Journal of the American Statistical Association*, 24(165A), 73–85.",
            "Draper, N. R., & Smith, H. (1998). *Applied Regression Analysis* (3rd ed.). Wiley.",
        ],
    )

# ---------------------------------------------------------------------------
# TAB 2: The Mean as an Estimator & What a 95% CI Means
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Tab 2: The Mean as an Estimator & What a 95% Confidence Interval Means")
    st.markdown(
        "Even when measuring a **single constant true value** $\\mu_{\\text{true}}$ (e.g., steady blood lactate "
        "at one fixed wattage) $N$ times under Gaussian measurement noise $\\sigma$, the sample mean $\\bar{x}$ is "
        "a noisy **estimator**—never the exact truth."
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
    k1.metric(
        "Sample Mean x̄",
        f"{est.sample_mean:.3f}",
        f"Error: {est.sample_mean - est.mu_true:+.3f}" if show_true_mean else None,
    )
    k2.metric(f"{conf_label} CI", f"[{est.ci_low:.2f}, {est.ci_high:.2f}]", f"±{est.ci_half_width:.2f}")
    k3.metric("Degrees of Freedom (N − 1)", f"{est.dof}", f"Student-t = {est.t_crit:.2f}")
    k4.metric("Captures True μ?", "Yes ✓" if est.captures_true else "Missed ✗" if show_true_mean else "Hidden")

    st.markdown("#### Repeated Experiments (Caterpillar Plot)")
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

    st.info(
        f"**Estimator Takeaway ({cat.n_captured}/{cat.n_repeats} = {cat.coverage_rate * 100:.0f}% captured μ = {mu_true:.2f}):** "
        f"The sample mean $\\bar{{x}}$ is an **estimator**, not the true value. A {conf_label} confidence interval "
        f"describes the long-run capture reliability of the procedure across repeated tests—it assumes independent "
        "Gaussian measurement noise and does **not** guarantee that $\\mu_{\\text{true}}$ sits near the center of one test."
    )

    render_export_buttons(
        lambda: plot_mean_caterpillar_mpl(cat),
        stem="fig2_ci_caterpillar",
        key_prefix="exp_m0_t2",
    )

    render_references_expander(
        explanation_md=(
            "Under the standard frequentist definition introduced by Neyman (1937), the unknown true value "
            "$\\mu_{\\text{true}}$ is fixed while the confidence interval $\\bar{x} \\pm t_{1-\\alpha/2,\\,N-1}\\,s/\\sqrt{N}$ "
            "is a **random interval** whose location and width vary with every new sample. Assuming independent "
            "Gaussian measurement errors, Student's $t$-distribution (Gosset, 1908) accounts for the extra uncertainty "
            "of estimating $\\sigma$ from a small sample $s$, ensuring that ~95% of repeated intervals contain "
            "$\\mu_{\\text{true}}$—while ~5% miss completely even with zero bias."
        ),
        citations=[
            "Student [Gosset, W. S.] (1908). The probable error of a mean. *Biometrika*, 6(1), 1–25.",
            "Neyman, J. (1937). Outline of a theory of statistical estimation based on the classical theory of probability. *Philosophical Transactions of the Royal Society A*, 236(767), 333–380.",
        ],
    )

# ---------------------------------------------------------------------------
# TAB 3: Extrapolation & Steep Exponential Curvature (Bridge to LT2)
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Tab 3: Extrapolation & Steep Exponential Curvature (Bridge to LT2)")
    st.markdown(
        "Real blood lactate curves do not bend mildly—they follow a **strongly J-shaped exponential rise** around LT2:\n\n"
        "$$y_{\\text{true}}(x) = 0.9 + 0.08\\,x + k \\cdot \\exp\\bigl(0.55\\,(x - 5.0)\\bigr)$$\n\n"
        "Move the **fit window** and **extrapolation distance** below to see two coupled failures simultaneously: "
        "(1) forcing a straight line onto an exponential bend creates window-dependent slope bias and inflated "
        "residuals, and (2) extending that line even slightly outside its sampled points makes the hyperbolic "
        "confidence band flare outward—directly previewing why intersecting two lines at LT2 amplifies uncertainty."
    )

    c1, c2, c3 = st.columns([1.1, 1.1, 1.1])
    exp_amp = c1.slider("Exponential Curvature Amplitude (k)", 0.0, 0.80, 0.35, 0.05, key="m0_s3_k")
    sigma_s3 = c2.slider("Measurement Noise σ", 0.05, 0.80, 0.25, 0.05, key="m0_s3_sigma")
    extrap_span = c3.slider("Extrapolation Distance (+Δx)", 0.0, 4.0, 2.0, 0.25, key="m0_s3_extrap")

    w1, w2, w3 = st.columns([1.6, 1.0, 1.0])
    fit_window = w1.slider(
        "Selectable Fit Window [x_min, x_max] (≥ 3 points)",
        min_value=0.0,
        max_value=10.0,
        value=(3.0, 8.0),
        step=1.0,
        key="m0_s3_window",
    )
    # Guard minimum window span so >= 3 of the 11 integer points [0..10] are always included
    win_lo, win_hi = float(fit_window[0]), float(fit_window[1])
    if win_hi - win_lo < 2.0:
        win_hi = min(10.0, win_lo + 2.0)
        win_lo = max(0.0, win_hi - 2.0)

    show_true_s3 = w2.checkbox("Reveal true exponential curve", value=True, key="m0_s3_true")
    show_resid_s3 = w3.checkbox("Show residual lack-of-fit", value=True, key="m0_s3_resid")

    exp_res = simulate_exponential_window_fit(
        n_total=11,
        exp_amplitude=exp_amp,
        sigma=sigma_s3,
        x_min=0.0,
        x_max=10.0,
        fit_x_min=win_lo,
        fit_x_max=win_hi,
        conf_level=conf_level,
        seed=int(st.session_state["found_seed"]),
    )

    st.plotly_chart(
        plot_exponential_curvature_plotly(
            exp_res,
            extrap_span=extrap_span,
            show_true=show_true_s3,
            show_residuals=show_resid_s3,
        ),
        width="stretch",
    )

    fit_s3 = exp_res.fit
    x_mid = float(fit_s3.x_mean)
    x_edge = float(np.max(fit_s3.x))
    x_ext = min(10.0 + extrap_span, x_edge + extrap_span)
    _, lo_mid, hi_mid = fit_s3.confidence_band(np.array([x_mid]))
    _, lo_edge, hi_edge = fit_s3.confidence_band(np.array([x_edge]))
    _, lo_ext, hi_ext = fit_s3.confidence_band(np.array([x_ext]))

    hw_mid = 0.5 * float(hi_mid[0] - lo_mid[0])
    hw_edge = 0.5 * float(hi_edge[0] - lo_edge[0])
    hw_ext = 0.5 * float(hi_ext[0] - lo_ext[0])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Fitted Slope on Window", f"{fit_s3.slope:.2f}", f"N_fit = {fit_s3.n} (dof = {fit_s3.dof})")
    k2.metric(f"Residual SE s_e vs True σ", f"{fit_s3.s_e:.2f} vs {sigma_s3:.2f}", f"{fit_s3.s_e / max(sigma_s3, 1e-9):.2f}× noise")
    k3.metric(f"CI Half-Width at Edge (x={x_edge:.0f})", f"±{hw_edge:.2f}", f"{hw_edge / max(hw_mid, 1e-9):.1f}× midpoint")
    k4.metric(f"CI Half-Width at x={x_ext:.1f}", f"±{hw_ext:.2f}", f"{hw_ext / max(hw_mid, 1e-9):.1f}× midpoint")

    st.info(
        "**Bridge to Lactate Step Tests (Page 2):** On a steep J-shaped lactate curve, shifting which 3–5 stages enter "
        "each straight-line window systematically tilts the fitted slope, leaves U-shaped lack-of-fit residuals that "
        "inflate $s_e$, and causes both confidence bands to flare right where the two lines extrapolate toward their "
        "intersection!"
    )

    render_export_buttons(
        lambda: plot_exponential_curvature_mpl(
            simulate_exponential_window_fit(
                n_total=11, exp_amplitude=exp_amp, sigma=sigma_s3, fit_x_min=1.0, fit_x_max=6.0, conf_level=conf_level, seed=int(st.session_state["found_seed"])
            ),
            exp_res,
            extrap_span=max(1.5, extrap_span),
        ),
        stem="fig3_extrapolation_exponential_curvature",
        key_prefix="exp_m0_t3",
    )

    render_references_expander(
        explanation_md=(
            "**Model misspecification (lack of fit)** occurs whenever a straight line is fitted to a genuinely "
            "nonlinear exponential process (Draper & Smith, 1998). Even if measurement noise were zero, the residuals "
            "form a systematic U-shaped curve, inflating the estimated residual standard error $s_e$ above the true "
            "device noise $\\sigma$ and making the fitted slope depend heavily on the chosen fit window. Simultaneously, "
            "the prediction variance grows quadratically with distance $(x - \\bar{x})^2$ outside the window. In "
            "incremental cycling step tests (Bentley et al., 2007), every curve-based threshold model confronts this "
            "exact tension between nonlinear lactate kinetics and sparse discrete stage sampling."
        ),
        citations=[
            "Draper, N. R., & Smith, H. (1998). *Applied Regression Analysis* (3rd ed.). Wiley.",
            "Bentley, D. J., Newell, J., & Bishop, D. (2007). Incremental exercise test design and analysis: implications for performance diagnostics in endurance athletes. *Sports Medicine*, 37(7), 575–586.",
        ],
    )
