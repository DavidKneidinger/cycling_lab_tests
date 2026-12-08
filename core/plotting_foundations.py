"""Interactive Plotly and publication-grade Matplotlib visualizers for Module 0 (Foundations).

All plots consume pure dataclasses from `core/foundations.py` and share the
unified palette and slide-styling helpers from `core/plotting.py`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from core.foundations import (
    ExponentialWindowFitResult,
    LinearFitResult,
    MeanCaterpillarResult,
    MeanEstimate,
    RepeatedLineFitsResult,
    true_polynomial_curve,
)
from core.theme import PALETTE, _base_plotly_layout, _despine, _hex_to_rgba, _mpl_slide_style


# ---------------------------------------------------------------------------
# Tab 1: Single Mean Experiment & CI Caterpillar Plot
# ---------------------------------------------------------------------------


def plot_mean_single_plotly(
    est: MeanEstimate,
    show_true: bool = True,
    title: str = "Single Experiment: Sample Mean & 95% Student-t Confidence Interval",
) -> go.Figure:
    """Dot plot of N noisy measurements with sample mean and Student-t CI bar."""
    fig = go.Figure()
    rng_jitter = np.random.default_rng(12345)
    y_jitter = rng_jitter.uniform(-0.08, 0.08, size=est.n)

    if show_true:
        fig.add_vline(
            x=est.mu_true,
            line={"color": PALETTE["true_curve"], "width": 2.5, "dash": "dash"},
            annotation_text=f"True μ = {est.mu_true:.2f}",
            annotation_position="top",
        )

    # Individual measurements
    fig.add_trace(
        go.Scatter(
            x=est.samples,
            y=y_jitter,
            mode="markers",
            marker={
                "color": PALETTE["navy"],
                "size": 11,
                "opacity": 0.85,
                "line": {"color": "#FFFFFF", "width": 1.4},
            },
            name=f"Measurements (N = {est.n})",
            hovertemplate="Measurement: %{x:.3f}<extra></extra>",
        )
    )

    ci_color = PALETTE["forest"] if (est.captures_true or not show_true) else PALETTE["crimson"]
    cl_pct = int(round(est.conf_level * 100))

    # Sample mean + horizontal CI bar
    fig.add_trace(
        go.Scatter(
            x=[est.sample_mean],
            y=[0.28],
            mode="markers",
            marker={"color": ci_color, "size": 13, "symbol": "diamond"},
            error_x={
                "type": "data",
                "array": [est.ci_half_width],
                "color": ci_color,
                "thickness": 3.0,
                "width": 10,
            },
            name=f"Sample Mean x̄ = {est.sample_mean:.2f} ± {est.ci_half_width:.2f} ({cl_pct}% CI)",
            hovertemplate=(
                f"x̄ = {est.sample_mean:.3f}<br>"
                f"{cl_pct}% CI: [{est.ci_low:.3f}, {est.ci_high:.3f}]<extra></extra>"
            ),
        )
    )

    _base_plotly_layout(fig, title, "Measured Value (e.g., Lactate, mmol/L)", "", height=320)
    fig.update_yaxes(
        range=[-0.25, 0.55],
        tickvals=[0.0, 0.28],
        ticktext=["Samples", f"x̄ & {cl_pct}% CI"],
        showgrid=False,
    )
    return fig


def plot_mean_caterpillar_plotly(
    cat: MeanCaterpillarResult,
    title: str | None = None,
) -> go.Figure:
    """Horizontal caterpillar plot of repeated CIs showing frequentist coverage."""
    cl_pct = int(round(cat.conf_level * 100))
    if title is None:
        title = (
            f"What a {cl_pct}% CI Actually Means: {cat.n_captured}/{cat.n_repeats} "
            f"({cat.coverage_rate * 100:.1f}%) Captured True μ = {cat.mu_true:.2f}"
        )

    fig = go.Figure()

    # True vertical line
    fig.add_vline(
        x=cat.mu_true,
        line={"color": PALETTE["true_curve"], "width": 2.5, "dash": "dash"},
        annotation_text=f"True μ = {cat.mu_true:.2f}",
        annotation_position="top",
    )

    cap_x, cap_y = [], []
    cap_mean_x, cap_mean_y = [], []
    miss_x, miss_y = [], []
    miss_mean_x, miss_mean_y = [], []

    for idx, est in enumerate(cat.estimates, start=1):
        if est.captures_true:
            cap_x.extend([est.ci_low, est.ci_high, None])
            cap_y.extend([idx, idx, None])
            cap_mean_x.append(est.sample_mean)
            cap_mean_y.append(idx)
        else:
            miss_x.extend([est.ci_low, est.ci_high, None])
            miss_y.extend([idx, idx, None])
            miss_mean_x.append(est.sample_mean)
            miss_mean_y.append(idx)

    fig.add_trace(
        go.Scatter(
            x=cap_x,
            y=cap_y,
            mode="lines",
            line={"color": PALETTE["forest"], "width": 2.2},
            name=f"Captured True μ ({cat.n_captured})",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cap_mean_x,
            y=cap_mean_y,
            mode="markers",
            marker={"color": PALETTE["forest"], "size": 5},
            showlegend=False,
            hovertemplate="Repeat #%{y}<br>x̄ = %{x:.3f} (Captured)<extra></extra>",
        )
    )

    if miss_mean_x:
        fig.add_trace(
            go.Scatter(
                x=miss_x,
                y=miss_y,
                mode="lines",
                line={"color": PALETTE["crimson"], "width": 2.6},
                name=f"Missed True μ ({cat.n_missed})",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=miss_mean_x,
                y=miss_mean_y,
                mode="markers",
                marker={"color": PALETTE["crimson"], "size": 6, "symbol": "x"},
                showlegend=False,
                hovertemplate="Repeat #%{y}<br>x̄ = %{x:.3f} (Missed)<extra></extra>",
            )
        )

    _base_plotly_layout(
        fig,
        title,
        "Estimated Value & Confidence Interval",
        "Repeated Experiment #",
        height=max(440, min(680, 260 + 5 * cat.n_repeats)),
    )
    fig.update_yaxes(range=[0, cat.n_repeats + 2])
    return fig


def plot_mean_caterpillar_mpl(
    cat: MeanCaterpillarResult,
    title: str | None = None,
    figsize: tuple[float, float] = (8.8, 6.0),
) -> Figure:
    """Publication-ready Matplotlib CI caterpillar plot."""
    cl_pct = int(round(cat.conf_level * 100))
    if title is None:
        title = (
            f"{cl_pct}% Confidence Interval Coverage (N = {cat.n}, σ = {cat.sigma_true:.2f}): "
            f"{cat.n_captured}/{cat.n_repeats} ({cat.coverage_rate * 100:.0f}%) Capture True μ"
        )

    with _mpl_slide_style():
        fig, ax = plt.subplots(figsize=figsize)
        ax.axvline(
            cat.mu_true,
            color=PALETTE["true_curve"],
            linestyle="--",
            linewidth=2.2,
            label=f"True Value μ = {cat.mu_true:.2f}",
            zorder=4,
        )

        labeled_cap = False
        labeled_miss = False
        for idx, est in enumerate(cat.estimates, start=1):
            if est.captures_true:
                color = PALETTE["forest"]
                lbl = f"Captures μ ({cat.n_captured}/{cat.n_repeats})" if not labeled_cap else None
                labeled_cap = True
                lw = 1.8
            else:
                color = PALETTE["crimson"]
                lbl = f"Misses μ ({cat.n_missed}/{cat.n_repeats})" if not labeled_miss else None
                labeled_miss = True
                lw = 2.4

            ax.plot([est.ci_low, est.ci_high], [idx, idx], color=color, linewidth=lw, label=lbl, zorder=2)
            ax.scatter([est.sample_mean], [idx], color=color, s=22, zorder=3)

        ax.set_xlabel("Estimated Value (e.g., Lactate, mmol/L)")
        ax.set_ylabel("Independent Repeated Experiment #")
        ax.set_ylim(0, cat.n_repeats + 2)
        ax.set_title(title, pad=12)
        ax.legend(loc="upper right")
        _despine(ax)
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Tabs 2 & 3: Linear Fit, Repeated Fits Fan, Extrapolation & Curvature Bias
# ---------------------------------------------------------------------------


def plot_linear_fit_plotly(
    fit: LinearFitResult,
    x_plot_min: float | None = None,
    x_plot_max: float | None = None,
    show_true: bool = True,
    repeated: RepeatedLineFitsResult | None = None,
    title: str | None = None,
) -> go.Figure:
    """Interactive OLS straight-line fit with exact Student-t confidence band."""
    x_lo = float(np.min(fit.x)) if x_plot_min is None else float(x_plot_min)
    x_hi = float(np.max(fit.x)) if x_plot_max is None else float(x_plot_max)
    x_grid = np.linspace(x_lo, x_hi, 250)
    y_hat, y_lo, y_hi = fit.confidence_band(x_grid)

    cl_pct = int(round(fit.conf_level * 100))
    if title is None:
        title = f"OLS Straight-Line Fit (N = {fit.n}, dof = {fit.dof}, t = {fit.t_crit:.2f})"

    fig = go.Figure()

    # Extrapolation shading if x_plot extends beyond sampled domain
    data_min = float(np.min(fit.x))
    data_max = float(np.max(fit.x))
    if x_lo < data_min - 1e-9:
        fig.add_vrect(
            x0=x_lo,
            x1=data_min,
            fillcolor=_hex_to_rgba(PALETTE["gold"], 0.08),
            line_width=0,
            annotation_text="Extrapolation",
            annotation_position="top left",
        )
    if x_hi > data_max + 1e-9:
        fig.add_vrect(
            x0=data_max,
            x1=x_hi,
            fillcolor=_hex_to_rgba(PALETTE["gold"], 0.08),
            line_width=0,
            annotation_text="Extrapolation",
            annotation_position="top right",
        )

    # Repeated-fit fan (if toggled on)
    if repeated is not None:
        for i, rf in enumerate(repeated.fits):
            y_r = rf.predict(x_grid)
            fig.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=y_r,
                    mode="lines",
                    line={"color": _hex_to_rgba(PALETTE["slate"], 0.22), "width": 1.1},
                    name=f"{repeated.n_repeats} Repeated Fits" if i == 0 else None,
                    showlegend=(i == 0),
                    hoverinfo="skip",
                )
            )

    # Confidence band
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_grid, x_grid[::-1]]),
            y=np.concatenate([y_hi, y_lo[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.32),
            line={"color": "rgba(0,0,0,0)"},
            name=f"{cl_pct}% Confidence Band (t = {fit.t_crit:.2f})",
            hoverinfo="skip",
        )
    )

    # Fitted OLS line
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=y_hat,
            mode="lines",
            line={"color": PALETTE["crimson"], "width": 3.0},
            name=f"OLS Fit: y = {fit.slope:.2f}x + {fit.intercept:.2f}",
            hovertemplate="x = %{x:.2f}<br>ŷ = %{y:.2f}<extra></extra>",
        )
    )

    # True curve/line
    if show_true:
        y_true_grid = true_polynomial_curve(x_grid, m_true=fit.m_true, b_true=fit.b_true, curvature=fit.curvature)
        lbl = (
            f"True Curve: {fit.b_true:.1f} + {fit.m_true:.2f}x + {fit.curvature:.3f}x²"
            if fit.curvature > 0
            else f"True Line: y = {fit.m_true:.2f}x + {fit.b_true:.1f}"
        )
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_true_grid,
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.6, "dash": "dash"},
                name=lbl,
                hovertemplate="x = %{x:.2f}<br>True y = %{y:.2f}<extra></extra>",
            )
        )

    # Observed points
    fig.add_trace(
        go.Scatter(
            x=fit.x,
            y=fit.y,
            mode="markers",
            marker={
                "color": PALETTE["navy"],
                "size": 10,
                "line": {"color": "#FFFFFF", "width": 1.6},
            },
            name=f"Observed Data (N = {fit.n})",
            hovertemplate="x = %{x:.2f}<br>y = %{y:.2f}<extra></extra>",
        )
    )

    _base_plotly_layout(fig, title, "x (Predictor, e.g., Power)", "y (Response, e.g., Lactate)", height=490)
    return fig


def plot_linear_fit_mpl(
    fit: LinearFitResult,
    x_plot_min: float | None = None,
    x_plot_max: float | None = None,
    show_true: bool = True,
    repeated: RepeatedLineFitsResult | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (8.8, 5.4),
) -> Figure:
    """Publication-ready Matplotlib OLS linear fit figure."""
    x_lo = float(np.min(fit.x)) if x_plot_min is None else float(x_plot_min)
    x_hi = float(np.max(fit.x)) if x_plot_max is None else float(x_plot_max)
    x_grid = np.linspace(x_lo, x_hi, 300)
    y_hat, y_lo, y_hi = fit.confidence_band(x_grid)
    cl_pct = int(round(fit.conf_level * 100))

    if title is None:
        title = f"OLS Straight-Line Fit (N = {fit.n}, dof = {fit.dof}, t = {fit.t_crit:.2f})"

    with _mpl_slide_style():
        fig, ax = plt.subplots(figsize=figsize)
        data_min = float(np.min(fit.x))
        data_max = float(np.max(fit.x))

        if x_lo < data_min - 1e-9:
            ax.axvspan(x_lo, data_min, color=PALETTE["gold"], alpha=0.09, zorder=0)
        if x_hi > data_max + 1e-9:
            ax.axvspan(data_max, x_hi, color=PALETTE["gold"], alpha=0.09, label="Extrapolation Region", zorder=0)

        if repeated is not None:
            for i, rf in enumerate(repeated.fits):
                ax.plot(
                    x_grid,
                    rf.predict(x_grid),
                    color=PALETTE["slate"],
                    alpha=0.18,
                    linewidth=1.0,
                    label=f"{repeated.n_repeats} Repeated Fits" if i == 0 else None,
                    zorder=1,
                )

        ax.fill_between(
            x_grid,
            y_lo,
            y_hi,
            color=PALETTE["uncertainty"],
            alpha=0.35,
            label=f"{cl_pct}% Confidence Band",
            zorder=2,
        )
        ax.plot(
            x_grid,
            y_hat,
            color=PALETTE["crimson"],
            linewidth=2.6,
            label=f"OLS Fit (m = {fit.slope:.2f} ± {fit.t_crit * fit.se_slope:.2f})",
            zorder=3,
        )
        if show_true:
            y_true_grid = true_polynomial_curve(
                x_grid, m_true=fit.m_true, b_true=fit.b_true, curvature=fit.curvature
            )
            lbl = "True Curved Function" if fit.curvature > 0 else "True Line"
            ax.plot(
                x_grid,
                y_true_grid,
                color=PALETTE["true_curve"],
                linestyle="--",
                linewidth=2.2,
                label=lbl,
                zorder=4,
            )

        ax.scatter(
            fit.x,
            fit.y,
            color=PALETTE["navy"],
            edgecolor="#FFFFFF",
            linewidth=1.2,
            s=65,
            label=f"Sampled Data (N = {fit.n})",
            zorder=5,
        )

        ax.set_xlabel("x (Predictor)")
        ax.set_ylabel("y (Measured Response)")
        ax.set_title(title, pad=12)
        ax.legend(loc="upper left")
        _despine(ax)
        fig.tight_layout()
        return fig


def plot_sample_size_comparison_mpl(
    fit_small: LinearFitResult,
    rep_small: RepeatedLineFitsResult,
    fit_large: LinearFitResult,
    rep_large: RepeatedLineFitsResult,
    figsize: tuple[float, float] = (12.4, 5.2),
) -> Figure:
    """Two-panel slide figure comparing N=4 vs N=25 OLS regression uncertainty."""
    with _mpl_slide_style():
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
        for ax, fit, rep in [
            (axes[0], fit_small, rep_small),
            (axes[1], fit_large, rep_large),
        ]:
            x_grid = np.linspace(float(np.min(fit.x)), float(np.max(fit.x)), 250)
            y_hat, y_lo, y_hi = fit.confidence_band(x_grid)
            y_true = true_polynomial_curve(x_grid, m_true=fit.m_true, b_true=fit.b_true, curvature=fit.curvature)

            for i, rf in enumerate(rep.fits):
                ax.plot(
                    x_grid,
                    rf.predict(x_grid),
                    color=PALETTE["slate"],
                    alpha=0.18,
                    linewidth=1.0,
                    label=f"{rep.n_repeats} Repeated Fits" if i == 0 else None,
                    zorder=1,
                )
            ax.fill_between(
                x_grid, y_lo, y_hi, color=PALETTE["uncertainty"], alpha=0.35, label="95% CI Band", zorder=2
            )
            ax.plot(x_grid, y_hat, color=PALETTE["crimson"], linewidth=2.4, label="Single OLS Fit", zorder=3)
            ax.plot(
                x_grid, y_true, color=PALETTE["true_curve"], linestyle="--", linewidth=2.0, label="True Line", zorder=4
            )
            ax.scatter(
                fit.x, fit.y, color=PALETTE["navy"], edgecolor="#FFFFFF", linewidth=1.0, s=55, label="Data", zorder=5
            )
            ax.set_title(
                f"N = {fit.n} Points (dof = {fit.dof}, t₀.₉₇₅ = {fit.t_crit:.2f})\n"
                f"Slope = {fit.slope:.2f} ± {fit.t_crit * fit.se_slope:.2f} (True = {fit.m_true:.2f})",
                pad=10,
            )
            ax.set_xlabel("x (Predictor)")
            ax.legend(loc="upper left", fontsize=9.2)
            _despine(ax)

        axes[0].set_ylabel("y (Measured Response)")
        fig.suptitle(
            "Why Small Samples Explode Linear-Fit Uncertainty (Same True Line, Same Noise σ)",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return fig


def plot_extrapolation_curvature_mpl(
    fit_linear_extrap: LinearFitResult,
    fit_curved: LinearFitResult,
    x_extrap_max: float = 15.0,
    figsize: tuple[float, float] = (12.4, 5.2),
) -> Figure:
    """Two-panel slide figure: (A) Extrapolation band flare, (B) Hidden curvature bias."""
    with _mpl_slide_style():
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Panel A: Extrapolation flare
        ax = axes[0]
        x_lo = float(np.min(fit_linear_extrap.x))
        x_data_max = float(np.max(fit_linear_extrap.x))
        xg = np.linspace(x_lo, x_extrap_max, 250)
        y_hat, y_lo, y_hi = fit_linear_extrap.confidence_band(xg)
        y_true = true_polynomial_curve(
            xg, m_true=fit_linear_extrap.m_true, b_true=fit_linear_extrap.b_true, curvature=0.0
        )

        ax.axvspan(x_data_max, x_extrap_max, color=PALETTE["gold"], alpha=0.10, label="Extrapolation Region")
        ax.fill_between(xg, y_lo, y_hi, color=PALETTE["uncertainty"], alpha=0.38, label="95% Confidence Band")
        ax.plot(xg, y_hat, color=PALETTE["crimson"], linewidth=2.4, label="OLS Fit")
        ax.plot(xg, y_true, color=PALETTE["true_curve"], linestyle="--", linewidth=2.0, label="True Line")
        ax.scatter(
            fit_linear_extrap.x,
            fit_linear_extrap.y,
            color=PALETTE["navy"],
            edgecolor="#FFFFFF",
            s=60,
            zorder=5,
            label=f"Sampled Data (N = {fit_linear_extrap.n})",
        )
        ax.set_title("A. Extrapolation Hyperbolic Band Flare", pad=10)
        ax.set_xlabel("x (Predictor)")
        ax.set_ylabel("y (Measured Response)")
        ax.legend(loc="upper left", fontsize=9.2)
        _despine(ax)

        # Panel B: Hidden curvature bias
        ax = axes[1]
        xg_c = np.linspace(float(np.min(fit_curved.x)), float(np.max(fit_curved.x)), 250)
        y_hat_c, y_lo_c, y_hi_c = fit_curved.confidence_band(xg_c)
        y_true_c = true_polynomial_curve(
            xg_c, m_true=fit_curved.m_true, b_true=fit_curved.b_true, curvature=fit_curved.curvature
        )

        ax.fill_between(xg_c, y_lo_c, y_hi_c, color=PALETTE["uncertainty"], alpha=0.38, label="95% Confidence Band")
        ax.plot(xg_c, y_hat_c, color=PALETTE["crimson"], linewidth=2.4, label="Straight-Line Fit")
        ax.plot(
            xg_c,
            y_true_c,
            color=PALETTE["true_curve"],
            linestyle="--",
            linewidth=2.2,
            label=f"True Curve (k = {fit_curved.curvature:.3f})",
        )
        ax.scatter(
            fit_curved.x,
            fit_curved.y,
            color=PALETTE["navy"],
            edgecolor="#FFFFFF",
            s=60,
            zorder=5,
            label=f"Sampled Data (N = {fit_curved.n})",
        )
        ax.set_title(
            f"B. Hidden Curvature Inflates Error & Bias\n"
            f"Residual SE s_e = {fit_curved.s_e:.2f} vs. True Noise σ = {fit_curved.sigma_true:.2f}",
            pad=10,
        )
        ax.set_xlabel("x (Predictor)")
        ax.legend(loc="upper left", fontsize=9.2)
        _despine(ax)

        fig.suptitle(
            "Why Linear Fits Fail on Step Tests: Extrapolation Flare & Model Misspecification",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return fig


def plot_exponential_curvature_plotly(
    res: ExponentialWindowFitResult,
    extrap_span: float = 2.0,
    show_true: bool = True,
    show_residuals: bool = True,
    title: str | None = None,
) -> go.Figure:
    """Interactive Plotly view of linear fit & extrapolation flare on a strongly J-bent exponential curve."""
    fit = res.fit
    cl_pct = int(round(fit.conf_level * 100))
    inc_x = res.x_all[res.included_mask]
    inc_y = res.y_all[res.included_mask]
    exc_x = res.x_all[~res.included_mask]
    exc_y = res.y_all[~res.included_mask]

    fit_lo = float(np.min(inc_x))
    fit_hi = float(np.max(inc_x))
    x_line_lo = max(res.x_domain_min, fit_lo - 0.5 * extrap_span)
    x_line_hi = min(res.x_domain_max + extrap_span, fit_hi + extrap_span)
    x_grid_line = np.linspace(x_line_lo, x_line_hi, 250)
    y_hat, y_lo, y_hi = fit.confidence_band(x_grid_line)

    x_grid_true = np.linspace(res.x_domain_min, max(res.x_domain_max, x_line_hi), 300)
    y_true_grid = np.asarray(res.true_curve(x_grid_true), dtype=float)

    if title is None:
        title = (
            f"Steep Exponential Curvature (k = {res.exp_amplitude:.2f}) & Extrapolation Flare "
            f"(Fit Window [{fit_lo:.1f}, {fit_hi:.1f}], N_fit = {fit.n})"
        )

    if show_residuals:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            row_heights=[0.70, 0.30],
            subplot_titles=("Linear Fit vs. True Steep Exponential Curve", "Residual Lack-of-Fit (Observed y − Linear Fit ŷ)"),
        )
    else:
        fig = go.Figure()

    def _add_trace(trace, row: int = 1) -> None:
        if show_residuals:
            fig.add_trace(trace, row=row, col=1)
        else:
            fig.add_trace(trace)

    # Highlight fit window & extrapolation regions
    vrect_kwargs = {"row": 1, "col": 1} if show_residuals else {}
    fig.add_vrect(
        x0=fit_lo,
        x1=fit_hi,
        fillcolor=_hex_to_rgba(PALETTE["navy"], 0.06),
        line_width=0,
        annotation_text="Selected Fit Window",
        annotation_position="top left",
        **vrect_kwargs,
    )
    if x_line_hi > fit_hi + 1e-6:
        fig.add_vrect(
            x0=fit_hi,
            x1=x_line_hi,
            fillcolor=_hex_to_rgba(PALETTE["gold"], 0.11),
            line_width=0,
            annotation_text="Extrapolation",
            annotation_position="top right",
            **vrect_kwargs,
        )
    if x_line_lo < fit_lo - 1e-6:
        fig.add_vrect(
            x0=x_line_lo,
            x1=fit_lo,
            fillcolor=_hex_to_rgba(PALETTE["gold"], 0.08),
            line_width=0,
            **vrect_kwargs,
        )

    # Confidence band
    _add_trace(
        go.Scatter(
            x=np.concatenate([x_grid_line, x_grid_line[::-1]]),
            y=np.concatenate([y_hi, y_lo[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.34),
            line={"color": "rgba(0,0,0,0)"},
            name=f"{cl_pct}% Confidence Band (t = {fit.t_crit:.2f})",
            hoverinfo="skip",
        ),
        row=1,
    )

    # OLS fit line
    _add_trace(
        go.Scatter(
            x=x_grid_line,
            y=y_hat,
            mode="lines",
            line={"color": PALETTE["crimson"], "width": 3.0},
            name=f"OLS Line on Window (m = {fit.slope:.2f})",
            hovertemplate="x = %{x:.2f}<br>Linear Fit ŷ = %{y:.2f}<extra></extra>",
        ),
        row=1,
    )

    # True steep exponential curve
    if show_true:
        _add_trace(
            go.Scatter(
                x=x_grid_true,
                y=y_true_grid,
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.6, "dash": "dash"},
                name=f"True Curve: 0.9 + 0.08x + {res.exp_amplitude:.2f}·exp(0.55(x−5))",
                hovertemplate="x = %{x:.2f}<br>True y = %{y:.2f}<extra></extra>",
            ),
            row=1,
        )

    # Excluded points
    if len(exc_x) > 0:
        _add_trace(
            go.Scatter(
                x=exc_x,
                y=exc_y,
                mode="markers",
                marker={
                    "color": "#FFFFFF",
                    "size": 9,
                    "symbol": "circle",
                    "line": {"color": PALETTE["slate"], "width": 2.0},
                },
                name=f"Excluded Points ({len(exc_x)})",
                hovertemplate="Excluded x = %{x:.2f}<br>y = %{y:.2f}<extra></extra>",
            ),
            row=1,
        )

    # Included points
    _add_trace(
        go.Scatter(
            x=inc_x,
            y=inc_y,
            mode="markers",
            marker={
                "color": PALETTE["navy"],
                "size": 10.5,
                "line": {"color": "#FFFFFF", "width": 1.6},
            },
            name=f"Included Fit Points (N = {fit.n})",
            hovertemplate="Included x = %{x:.2f}<br>y = %{y:.2f}<extra></extra>",
        ),
        row=1,
    )

    if show_residuals:
        fig.add_hline(y=0.0, line={"color": PALETTE["true_curve"], "width": 1.4, "dash": "dash"}, row=2, col=1)
        # Stem lines + markers for residual lack-of-fit
        stem_x, stem_y = [], []
        for xi, ri in zip(inc_x, res.residuals_included):
            stem_x.extend([xi, xi, None])
            stem_y.extend([0.0, ri, None])
        _add_trace(
            go.Scatter(
                x=stem_x,
                y=stem_y,
                mode="lines",
                line={"color": PALETTE["crimson"], "width": 2.0},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=2,
        )
        _add_trace(
            go.Scatter(
                x=inc_x,
                y=res.residuals_included,
                mode="markers",
                marker={"color": PALETTE["crimson"], "size": 9},
                name="Residuals (U-Shape = Curvature Bias)",
                hovertemplate="x = %{x:.2f}<br>Residual (y − ŷ) = %{y:+.2f}<extra></extra>",
            ),
            row=2,
        )
        fig.update_layout(
            title={"text": title, "x": 0.02, "font": {"size": 16.5}},
            template="plotly_white",
            height=600,
            margin={"l": 65, "r": 30, "t": 75, "b": 55},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1.0},
            hovermode="closest",
            font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
        )
        fig.update_yaxes(title_text="y (LT2-like Response)", gridcolor=PALETTE["light_grid"], row=1, col=1)
        fig.update_yaxes(title_text="Residual (y − ŷ)", gridcolor=PALETTE["light_grid"], row=2, col=1)
        fig.update_xaxes(title_text="x (Intensity / Stage Index)", gridcolor=PALETTE["light_grid"], row=2, col=1)
        fig.update_xaxes(gridcolor=PALETTE["light_grid"], row=1, col=1)
    else:
        _base_plotly_layout(fig, title, "x (Intensity / Stage Index)", "y (LT2-like Response)", height=480)

    return fig


def plot_exponential_curvature_mpl(
    res_low_window: ExponentialWindowFitResult,
    res_high_window: ExponentialWindowFitResult,
    extrap_span: float = 2.0,
    figsize: tuple[float, float] = (12.6, 5.4),
) -> Figure:
    """Two-panel slide figure showing steep LT2-like exponential curvature, window bias & extrapolation flare."""
    with _mpl_slide_style():
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
        panels = [
            (axes[0], res_low_window, "A. Early/Mid Window + Extrapolation Flare"),
            (axes[1], res_high_window, "B. Shifted Window on Steep Exponential Bend"),
        ]
        for idx, (ax, res, panel_title) in enumerate(panels):
            fit = res.fit
            inc_x = res.x_all[res.included_mask]
            inc_y = res.y_all[res.included_mask]
            exc_x = res.x_all[~res.included_mask]
            exc_y = res.y_all[~res.included_mask]
            fit_lo = float(np.min(inc_x))
            fit_hi = float(np.max(inc_x))
            x_line_lo = max(res.x_domain_min, fit_lo - 0.5 * extrap_span)
            x_line_hi = min(res.x_domain_max + extrap_span, fit_hi + extrap_span)

            xg_line = np.linspace(x_line_lo, x_line_hi, 250)
            y_hat, y_lo, y_hi = fit.confidence_band(xg_line)
            xg_true = np.linspace(res.x_domain_min, max(res.x_domain_max, x_line_hi), 300)
            y_true = np.asarray(res.true_curve(xg_true), dtype=float)

            ax.axvspan(fit_lo, fit_hi, color=PALETTE["navy"], alpha=0.06, zorder=0)
            if x_line_hi > fit_hi + 1e-6:
                ax.axvspan(fit_hi, x_line_hi, color=PALETTE["gold"], alpha=0.11, label="Extrapolation Region", zorder=0)

            ax.fill_between(xg_line, y_lo, y_hi, color=PALETTE["uncertainty"], alpha=0.38, label="95% CI Band", zorder=2)
            ax.plot(xg_line, y_hat, color=PALETTE["crimson"], lw=2.5, label=f"OLS Fit (m = {fit.slope:.2f})", zorder=3)
            ax.plot(
                xg_true,
                y_true,
                color=PALETTE["true_curve"],
                ls="--",
                lw=2.2,
                label=f"True J-Curve (k = {res.exp_amplitude:.2f})",
                zorder=4,
            )
            if len(exc_x) > 0:
                ax.scatter(
                    exc_x, exc_y, facecolors="#FFFFFF", edgecolors=PALETTE["slate"], s=52, lw=1.6, zorder=5, label="Excluded Points"
                )
            ax.scatter(
                inc_x, inc_y, color=PALETTE["navy"], edgecolor="#FFFFFF", s=65, lw=1.1, zorder=6, label=f"Included (N = {fit.n})"
            )
            ax.set_title(
                f"{panel_title}\nWindow [{fit_lo:.0f}, {fit_hi:.0f}] | s_e = {fit.s_e:.2f} vs. σ = {res.sigma_true:.2f}",
                pad=10,
            )
            ax.set_xlabel("x (Intensity / Stage Index)")
            if idx == 0:
                ax.set_ylabel("y (LT2-like Response)")
            ax.legend(loc="upper left", fontsize=8.8)
            _despine(ax)

        fig.suptitle(
            "Bridge to LT2: Straight Lines on a Steep Exponential Curve Create Window Bias & Extrapolation Flare",
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return fig
