"""Interactive Plotly and publication-grade Matplotlib plotting functions for Module 1.

All visualizers consume pure data/fit dataclasses from core/ (never recomputing
statistics inside the UI or notebooks). Matplotlib figures are styled for
high-legibility presentation slides and clean vector (.pdf, .svg) + high-DPI
(.png) export.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from core.fitting import LT2MonteCarloResult, PiecewiseFitResult
from core.generator import AthleteProfile, StepProtocol, StepTestData
from core.lactate_physiology import (
    CombinedTestMCResult,
    DomainName,
    PhysiologicalStepTestResult,
    StepDurationSweepResult,
    ZoneStepTrace,
)
from core.lt1 import LT1Estimate, LT1MonteCarloResult
from core.theme import (
    LT1_COLORS,
    PALETTE,
    _base_plotly_layout,
    _despine,
    _hex_to_rgba,
    _mpl_slide_style,
    figure_to_bytes,
    save_figure,
)

__all__ = [
    "PALETTE",
    "LT1_COLORS",
    "save_figure",
    "figure_to_bytes",
    "plot_step_test_plotly",
    "plot_step_test_mpl",
    "plot_step_test_time_plotly",
    "plot_step_test_time_mpl",
    "plot_lt1_single_plotly",
    "plot_lt1_time_plotly",
    "plot_lt1_mc_plotly",
    "plot_lt1_combined_mpl",
    "plot_piecewise_fit_plotly",
    "plot_piecewise_fit_mpl",
    "plot_piecewise_time_plotly",
    "plot_piecewise_time_mpl",
    "plot_interval_comparison_mpl",
    "plot_split_sensitivity_plotly",
    "plot_split_sensitivity_mpl",
    "plot_lt2_monte_carlo_plotly",
    "plot_lt2_monte_carlo_mpl",
    "plot_protocol_comparison_mpl",
    "plot_zone_kinetics_plotly",
    "plot_zone_kinetics_mpl",
    "plot_phys_step_test_plotly",
    "plot_duration_curves_plotly",
    "plot_step_duration_shift_plotly",
    "plot_step_duration_shift_mpl",
    "plot_combined_test_mc_plotly",
    "plot_combined_test_mc_mpl",
]


# ---------------------------------------------------------------------------
# Stage 1: True Curve vs Noisy Step Test
# ---------------------------------------------------------------------------


def plot_step_test_plotly(
    data: StepTestData,
    athlete: AthleteProfile,
    protocol: StepProtocol,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    ghost_runs: list[StepTestData] | None = None,
    title: str = "True Physiological Lactate Curve vs. Noisy Step Test",
) -> go.Figure:
    """Interactive Plotly view of the underlying smooth curve and noisy stage samples."""
    fig = go.Figure()
    p_grid = np.linspace(protocol.min_power - 10.0, protocol.max_power + 10.0, 300)

    if ghost_runs:
        for i, run in enumerate(ghost_runs):
            fig.add_trace(
                go.Scatter(
                    x=run.power_obs,
                    y=run.lac_obs,
                    mode="markers+lines",
                    line={"color": _hex_to_rgba(PALETTE["slate"], 0.22), "width": 1},
                    marker={"color": _hex_to_rgba(PALETTE["slate"], 0.25), "size": 5},
                    name="Repeat Test-Retest Draws" if i == 0 else None,
                    showlegend=(i == 0),
                    hoverinfo="skip",
                )
            )

    if show_true_curve:
        l_grid = athlete.true_lactate(p_grid)
        fig.add_trace(
            go.Scatter(
                x=p_grid,
                y=l_grid,
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 3, "dash": "dash"},
                name="True Smooth Curve L(P)",
                hovertemplate="Power: %{x:.1f} W<br>True Lactate: %{y:.2f} mmol/L<extra></extra>",
            )
        )
        if athlete.dip_amplitude > 0:
            p_min_dip, l_min_dip = athlete.true_minimum(protocol.min_power, protocol.max_power)
            fig.add_trace(
                go.Scatter(
                    x=[p_min_dip],
                    y=[l_min_dip],
                    mode="markers",
                    marker={"color": PALETTE["emerald"], "size": 10, "symbol": "diamond"},
                    name=f"True Minimum ({p_min_dip:.0f} W, {l_min_dip:.2f} mmol/L)",
                    hovertemplate="True Curve Minimum<br>%{x:.1f} W, %{y:.2f} mmol/L<extra></extra>",
                )
            )

    err_x = {"type": "data", "array": data.power_sd, "visible": show_error_bars, "color": PALETTE["obs_points"], "thickness": 1.3}
    err_y = {"type": "data", "array": data.lac_sd, "visible": show_error_bars, "color": PALETTE["obs_points"], "thickness": 1.3}

    fig.add_trace(
        go.Scatter(
            x=data.power_obs,
            y=data.lac_obs,
            mode="markers",
            marker={"color": PALETTE["obs_points"], "size": 9, "line": {"color": "#FFFFFF", "width": 1.5}},
            error_x=err_x,
            error_y=err_y,
            name="Observed Stages (±1σ x & y)",
            hovertemplate="Measured Power: %{x:.1f} W<br>Measured Lactate: %{y:.2f} mmol/L<extra></extra>",
        )
    )

    _base_plotly_layout(fig, title, "Power (W)", "Blood Lactate (mmol/L)")
    fig.update_yaxes(rangemode="tozero")
    return fig


def plot_step_test_mpl(
    data: StepTestData,
    athlete: AthleteProfile,
    protocol: StepProtocol,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    ghost_runs: list[StepTestData] | None = None,
    title: str = "Smooth Physiological Reality vs. Noisy Step-Test Sampling",
    figsize: tuple[float, float] = (8.8, 5.2),
) -> Figure:
    """Publication-ready Matplotlib figure for Stage 1."""
    with _mpl_slide_style():
        fig, ax = plt.subplots(figsize=figsize)
        p_grid = np.linspace(protocol.min_power - 10.0, protocol.max_power + 10.0, 300)

        if ghost_runs:
            for i, run in enumerate(ghost_runs):
                ax.plot(
                    run.power_obs,
                    run.lac_obs,
                    "-o",
                    color=PALETTE["slate"],
                    alpha=0.18,
                    linewidth=1.0,
                    markersize=3.5,
                    label=f"Simulated Repeats (n={len(ghost_runs)})" if i == 0 else None,
                    zorder=1,
                )

        if show_true_curve:
            ax.plot(
                p_grid,
                athlete.true_lactate(p_grid),
                linestyle="--",
                color=PALETTE["true_curve"],
                linewidth=2.4,
                label="True Smooth Curve L(P)",
                zorder=2,
            )
            if athlete.dip_amplitude > 0:
                p_min_dip, l_min_dip = athlete.true_minimum(protocol.min_power, protocol.max_power)
                ax.scatter(
                    [p_min_dip],
                    [l_min_dip],
                    marker="D",
                    s=65,
                    color=PALETTE["emerald"],
                    zorder=4,
                    label=f"True Initial Dip Min ({p_min_dip:.0f} W)",
                )

        if show_error_bars:
            ax.errorbar(
                data.power_obs,
                data.lac_obs,
                xerr=data.power_sd,
                yerr=data.lac_sd,
                fmt="o",
                color=PALETTE["obs_points"],
                ecolor=PALETTE["obs_points"],
                elinewidth=1.2,
                capsize=3,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.0,
                label="Single Test Observations (±1σ P & L)",
                zorder=5,
            )
        else:
            ax.scatter(
                data.power_obs,
                data.lac_obs,
                s=55,
                color=PALETTE["obs_points"],
                edgecolors="white",
                linewidths=1.0,
                label="Single Test Observations",
                zorder=5,
            )

        ax.set_title(title, pad=12)
        ax.set_xlabel("Mechanical Power (W)")
        ax.set_ylabel("Blood Lactate (mmol/L)")
        ax.set_ylim(bottom=0.0)
        _despine(ax)
        ax.legend(loc="upper left")
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Stage 2: LT1 Criteria Comparison & Monte Carlo Instability
# ---------------------------------------------------------------------------


def plot_lt1_single_plotly(
    data: StepTestData,
    athlete: AthleteProfile,
    protocol: StepProtocol,
    estimates: dict[str, LT1Estimate],
    show_true_curve: bool = True,
) -> go.Figure:
    """Single step test overlaid with all LT1 detection thresholds and markers."""
    fig = go.Figure()
    p_grid = np.linspace(protocol.min_power - 10.0, protocol.max_power + 10.0, 300)

    if show_true_curve:
        fig.add_trace(
            go.Scatter(
                x=p_grid,
                y=athlete.true_lactate(p_grid),
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.2, "dash": "dash"},
                name="True Smooth Curve",
            )
        )

    order = np.argsort(data.power_obs)
    fig.add_trace(
        go.Scatter(
            x=data.power_obs[order],
            y=data.lac_obs[order],
            mode="lines+markers",
            line={"color": _hex_to_rgba(PALETTE["obs_points"], 0.45), "width": 1.8},
            marker={"color": PALETTE["obs_points"], "size": 8},
            error_x={"type": "data", "array": data.power_sd[order], "visible": True, "thickness": 1.0},
            error_y={"type": "data", "array": data.lac_sd[order], "visible": True, "thickness": 1.0},
            name="Observed Stages",
        )
    )

    for method, est in estimates.items():
        if not est.valid or est.power is None or est.lactate is None:
            continue
        color = LT1_COLORS.get(method, PALETTE["amber"])
        fig.add_vline(
            x=est.power,
            line_width=2.0,
            line_dash="dot",
            line_color=color,
        )
        fig.add_trace(
            go.Scatter(
                x=[est.power],
                y=[est.lactate],
                mode="markers",
                marker={"color": color, "size": 12, "symbol": "star", "line": {"color": "#FFFFFF", "width": 1.2}},
                name=f"{est.label}: {est.power:.1f} W",
                hovertemplate=f"{est.label}<br>LT1 Power: %{{x:.1f}} W<br>Lactate: %{{y:.2f}} mmol/L<extra></extra>",
            )
        )

    _base_plotly_layout(
        fig,
        "LT1 Definition Disagreement on a Single Noisy Step Test",
        "Power (W)",
        "Blood Lactate (mmol/L)",
        height=440,
    )
    fig.update_yaxes(rangemode="tozero")
    return fig


def plot_lt1_mc_plotly(mc_result: LT1MonteCarloResult) -> go.Figure:
    """Monte Carlo sampling distributions of LT1 power across detection criteria."""
    fig = go.Figure()
    methods = list(mc_result.results.keys())

    for method in methods:
        st = mc_result.results[method]
        if st.n_valid == 0:
            continue
        color = LT1_COLORS.get(method, PALETTE["amber"])
        fig.add_trace(
            go.Violin(
                x=st.samples,
                y=[st.label] * len(st.samples),
                orientation="h",
                side="positive",
                width=1.4,
                points=False,
                line_color=color,
                fillcolor=_hex_to_rgba(color, 0.35),
                name=st.label,
                hoverinfo="skip",
            )
        )
        # 95% interval bar + median marker
        fig.add_trace(
            go.Scatter(
                x=[st.ci_95_low, st.median, st.ci_95_high],
                y=[st.label, st.label, st.label],
                mode="lines+markers",
                line={"color": color, "width": 3.5},
                marker={"size": [8, 11, 8], "symbol": ["line-ns-open", "circle", "line-ns-open"], "color": color},
                showlegend=False,
                hovertemplate=(
                    f"{st.label}<br>Median: {st.median:.1f} W<br>"
                    f"95% Range: [{st.ci_95_low:.1f}, {st.ci_95_high:.1f}] W "
                    f"(width {st.width_95:.1f} W)<extra></extra>"
                ),
            )
        )
        if st.true_continuous is not None:
            fig.add_trace(
                go.Scatter(
                    x=[st.true_continuous],
                    y=[st.label],
                    mode="markers",
                    marker={"color": PALETTE["true_curve"], "size": 10, "symbol": "diamond"},
                    showlegend=False,
                    hovertemplate=f"True Continuous Reference: {st.true_continuous:.1f} W<extra></extra>",
                )
            )

    _base_plotly_layout(
        fig,
        f"LT1 Test-Retest Instability Across Definitions (Monte Carlo N={mc_result.n_sim})",
        "Estimated LT1 Power (W)",
        "LT1 Criterion",
        height=420,
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_lt1_combined_mpl(
    data: StepTestData,
    athlete: AthleteProfile,
    protocol: StepProtocol,
    estimates: dict[str, LT1Estimate],
    mc_result: LT1MonteCarloResult,
    figsize: tuple[float, float] = (13.0, 5.2),
) -> Figure:
    """Two-panel publication-ready slide figure for LT1 fragility."""
    with _mpl_slide_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.05, 1.15]})

        # Left panel: single noisy test + thresholds
        p_grid = np.linspace(protocol.min_power - 8.0, protocol.max_power + 8.0, 300)
        ax1.plot(p_grid, athlete.true_lactate(p_grid), "--", color=PALETTE["true_curve"], lw=2.0, label="True Curve")
        order = np.argsort(data.power_obs)
        ax1.errorbar(
            data.power_obs[order],
            data.lac_obs[order],
            xerr=data.power_sd[order],
            yerr=data.lac_sd[order],
            fmt="-o",
            color=PALETTE["obs_points"],
            ecolor=PALETTE["obs_points"],
            elinewidth=1.0,
            capsize=2.5,
            markersize=6,
            alpha=0.85,
            label="Observed Test",
        )
        for method, est in estimates.items():
            if not est.valid or est.power is None or est.lactate is None:
                continue
            color = LT1_COLORS.get(method, PALETTE["amber"])
            ax1.axvline(est.power, color=color, linestyle=":", linewidth=1.8, alpha=0.9)
            ax1.scatter(
                [est.power],
                [est.lactate],
                marker="*",
                s=150,
                color=color,
                edgecolors="white",
                linewidths=0.6,
                zorder=6,
                label=f"{est.label} ({est.power:.0f} W)",
            )
        ax1.set_title("A. Single-Test LT1 Estimates")
        ax1.set_xlabel("Mechanical Power (W)")
        ax1.set_ylabel("Blood Lactate (mmol/L)")
        ax1.set_ylim(bottom=0.0)
        _despine(ax1)
        ax1.legend(loc="upper left", fontsize=8.8)

        # Right panel: Monte Carlo distributions + 95% intervals
        methods = list(mc_result.results.keys())
        y_positions = np.arange(len(methods))
        for idx, method in enumerate(methods):
            st = mc_result.results[method]
            color = LT1_COLORS.get(method, PALETTE["amber"])
            if st.n_valid > 1:
                parts = ax2.violinplot(
                    [st.samples],
                    positions=[idx],
                    orientation="horizontal",
                    widths=0.65,
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                )
                for body in parts["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.28)
                ax2.plot([st.ci_95_low, st.ci_95_high], [idx, idx], color=color, lw=3.2, solid_capstyle="round")
                ax2.scatter([st.median], [idx], color=color, s=55, zorder=5)
                if st.true_continuous is not None:
                    ax2.scatter(
                        [st.true_continuous],
                        [idx],
                        marker="D",
                        s=55,
                        color=PALETTE["true_curve"],
                        zorder=6,
                        label="True Curve Reference" if idx == 0 else None,
                    )
                ax2.text(
                    st.ci_95_high + 3.0,
                    idx,
                    f"95% width: {st.width_95:.0f} W",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=color,
                )

        ax2.set_yticks(y_positions)
        ax2.set_yticklabels([mc_result.results[m].label for m in methods])
        ax2.invert_yaxis()
        ax2.set_title(f"B. Monte Carlo Repeatability (N={mc_result.n_sim})")
        ax2.set_xlabel("Estimated LT1 Power (W)")
        xlim = ax2.get_xlim()
        ax2.set_xlim(xlim[0], xlim[1] + 55.0)
        _despine(ax2)
        ax2.legend(loc="lower right", fontsize=9.0)

        fig.suptitle("Why LT1 Fails in Step Tests: Definition Bias & Horizontal Noise Amplification", fontsize=14.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Stage 3: Piecewise Linear Fit (ODR/WLS) & Covariance-Propagated LT2 CI
# ---------------------------------------------------------------------------


def _segment_grids(
    data: StepTestData, fit: PiecewiseFitResult
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sensible plotting grids extending each line past the intersection."""
    p_obs = data.power_obs
    x_min = float(np.min(p_obs[fit.start_idx:]))
    x_max = float(np.max(p_obs))
    x1_end = float(p_obs[fit.split_idx - 1])
    x2_start = float(p_obs[fit.split_idx])

    if fit.valid and np.isfinite(fit.x_star):
        g1_hi = min(x_max, max(x1_end, fit.x_star) + 25.0)
        g2_lo = max(x_min, min(x2_start, fit.x_star) - 25.0)
    else:
        g1_hi = min(x_max, x1_end + 30.0)
        g2_lo = max(x_min, x2_start - 30.0)

    grid1 = np.linspace(x_min - 5.0, g1_hi, 120)
    grid2 = np.linspace(g2_lo, x_max + 5.0, 120)
    return grid1, grid2


def plot_piecewise_fit_plotly(
    data: StepTestData,
    fit: PiecewiseFitResult,
    athlete: AthleteProfile | None = None,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    title: str | None = None,
) -> go.Figure:
    """Interactive Plotly figure of two-segment ODR/WLS fit with full-covariance bands & LT2 CI."""
    fig = go.Figure()
    p_obs = data.power_obs
    l_obs = data.lac_obs
    x_min, x_max = float(np.min(p_obs)), float(np.max(p_obs))

    interval_label = "95% Student-t CI" if fit.interval_mode == "95ci" else "±1σ Band"
    if title is None:
        title = f"Piecewise {fit.method.upper()} Fit & Full-Covariance LT2 Uncertainty ({interval_label})"

    if show_true_curve and athlete is not None:
        p_grid = np.linspace(x_min - 10.0, x_max + 10.0, 250)
        fig.add_trace(
            go.Scatter(
                x=p_grid,
                y=athlete.true_lactate(p_grid),
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.0, "dash": "dash"},
                name="True Smooth Curve",
            )
        )

    grid1, grid2 = _segment_grids(data, fit)
    y1_hat, _, y1_lo, y1_hi = fit.line1.predict_band(grid1)
    y2_hat, _, y2_lo, y2_hi = fit.line2.predict_band(grid2)

    # Line 1 band + fit
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([grid1, grid1[::-1]]),
            y=np.concatenate([y1_hi, y1_lo[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(PALETTE["line1"], 0.18),
            line={"color": "rgba(255,255,255,0)"},
            name=f"Line 1 {interval_label} (dof={fit.line1.dof})",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid1,
            y=y1_hat,
            mode="lines",
            line={"color": PALETTE["line1"], "width": 2.8},
            name=f"Line 1 (n={fit.line1.n_points}, res_var={fit.line1.res_var:.2f})",
        )
    )

    # Line 2 band + fit
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([grid2, grid2[::-1]]),
            y=np.concatenate([y2_hi, y2_lo[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(PALETTE["line2"], 0.18),
            line={"color": "rgba(255,255,255,0)"},
            name=f"Line 2 {interval_label} (dof={fit.line2.dof})",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid2,
            y=y2_hat,
            mode="lines",
            line={"color": PALETTE["line2"], "width": 2.8},
            name=f"Line 2 (n={fit.line2.n_points}, res_var={fit.line2.res_var:.2f})",
        )
    )

    # Excluded low stages (if start_idx > 0)
    if fit.start_idx > 0:
        fig.add_trace(
            go.Scatter(
                x=p_obs[: fit.start_idx],
                y=l_obs[: fit.start_idx],
                mode="markers",
                marker={"color": PALETTE["slate"], "size": 8, "symbol": "circle-open", "line": {"width": 2}},
                name="Excluded Dip Stage(s)",
            )
        )

    # Segment 1 & 2 observed points
    for seg_slice, color, seg_name in [
        (slice(fit.start_idx, fit.split_idx), PALETTE["line1"], "Low Segment Points"),
        (slice(fit.split_idx, len(p_obs)), PALETTE["line2"], "High Segment Points"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=p_obs[seg_slice],
                y=l_obs[seg_slice],
                mode="markers",
                marker={"color": color, "size": 9, "line": {"color": "#FFFFFF", "width": 1.5}},
                error_x={"type": "data", "array": data.power_sd[seg_slice], "visible": show_error_bars, "color": color, "thickness": 1.3},
                error_y={"type": "data", "array": data.lac_sd[seg_slice], "visible": show_error_bars, "color": color, "thickness": 1.3},
                name=seg_name,
            )
        )

    # LT2 intersection + CI band
    if fit.valid and np.isfinite(fit.x_star):
        fig.add_vrect(
            x0=fit.ci_low,
            x1=fit.ci_high,
            fillcolor=_hex_to_rgba(PALETTE["lt2"], 0.14),
            line_width=0,
            annotation_text=f"LT2: {fit.x_star:.1f} ± {fit.ci_half_width:.1f} W",
            annotation_position="top",
            annotation_font={"color": PALETTE["lt2"], "size": 13},
        )
        fig.add_vline(x=fit.x_star, line_width=2.0, line_dash="dot", line_color=PALETTE["lt2"])
        fig.add_trace(
            go.Scatter(
                x=[fit.x_star],
                y=[fit.y_star],
                mode="markers",
                marker={"color": PALETTE["lt2"], "size": 13, "symbol": "diamond", "line": {"color": "#FFFFFF", "width": 1.6}},
                error_x={"type": "data", "array": [fit.ci_half_width], "visible": True, "color": PALETTE["lt2"], "thickness": 2.5},
                name=f"LT2 ({interval_label}: ±{fit.ci_half_width:.1f} W)",
                hovertemplate=(
                    f"LT2 Power: {fit.x_star:.1f} W<br>"
                    f"Interval: [{fit.ci_low:.1f}, {fit.ci_high:.1f}] W<br>"
                    f"SE: {fit.se_x_star:.1f} W | ν_eff: {fit.dof_eff:.2f}<extra></extra>"
                ),
            )
        )

    _base_plotly_layout(fig, title, "Power (W)", "Blood Lactate (mmol/L)", height=520)
    y_top = float(np.max(l_obs)) * 1.18
    fig.update_yaxes(range=[0.0, y_top])
    return fig


def plot_piecewise_fit_mpl(
    data: StepTestData,
    fit: PiecewiseFitResult,
    athlete: AthleteProfile | None = None,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (9.2, 5.6),
    ax: plt.Axes | None = None,
) -> Figure:
    """Publication-ready Matplotlib figure for piecewise linear LT2 fit."""
    with _mpl_slide_style():
        created_fig = ax is None
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        p_obs = data.power_obs
        l_obs = data.lac_obs
        x_min, x_max = float(np.min(p_obs)), float(np.max(p_obs))
        interval_label = "95% Student-t CI" if fit.interval_mode == "95ci" else "±1σ Band"

        if show_true_curve and athlete is not None:
            p_grid = np.linspace(x_min - 8.0, x_max + 8.0, 250)
            ax.plot(p_grid, athlete.true_lactate(p_grid), "--", color=PALETTE["true_curve"], lw=1.8, alpha=0.8, label="True Smooth Curve")

        grid1, grid2 = _segment_grids(data, fit)
        y1_hat, _, y1_lo, y1_hi = fit.line1.predict_band(grid1)
        y2_hat, _, y2_lo, y2_hi = fit.line2.predict_band(grid2)

        ax.fill_between(grid1, y1_lo, y1_hi, color=PALETTE["line1"], alpha=0.18)
        ax.plot(grid1, y1_hat, color=PALETTE["line1"], lw=2.4, label=f"Line 1 (n={fit.line1.n_points}, res_var={fit.line1.res_var:.2f})")

        ax.fill_between(grid2, y2_lo, y2_hi, color=PALETTE["line2"], alpha=0.18)
        ax.plot(grid2, y2_hat, color=PALETTE["line2"], lw=2.4, label=f"Line 2 (n={fit.line2.n_points}, res_var={fit.line2.res_var:.2f})")

        if fit.start_idx > 0:
            ax.scatter(
                p_obs[: fit.start_idx],
                l_obs[: fit.start_idx],
                facecolors="none",
                edgecolors=PALETTE["slate"],
                s=60,
                linewidths=1.8,
                label="Excluded Dip Stage(s)",
                zorder=4,
            )

        for seg_slice, color in [
            (slice(fit.start_idx, fit.split_idx), PALETTE["line1"]),
            (slice(fit.split_idx, len(p_obs)), PALETTE["line2"]),
        ]:
            if show_error_bars:
                ax.errorbar(
                    p_obs[seg_slice],
                    l_obs[seg_slice],
                    xerr=data.power_sd[seg_slice],
                    yerr=data.lac_sd[seg_slice],
                    fmt="o",
                    color=color,
                    ecolor=color,
                    elinewidth=1.1,
                    capsize=2.5,
                    markersize=6.5,
                    markeredgecolor="white",
                    markeredgewidth=0.9,
                    zorder=5,
                )
            else:
                ax.scatter(p_obs[seg_slice], l_obs[seg_slice], color=color, s=50, edgecolors="white", zorder=5)

        if fit.valid and np.isfinite(fit.x_star):
            ax.axvspan(fit.ci_low, fit.ci_high, color=PALETTE["lt2"], alpha=0.13, zorder=1)
            ax.axvline(fit.x_star, color=PALETTE["lt2"], linestyle=":", lw=2.0, zorder=3)
            ax.errorbar(
                [fit.x_star],
                [fit.y_star],
                xerr=[fit.ci_half_width],
                fmt="D",
                color=PALETTE["lt2"],
                ecolor=PALETTE["lt2"],
                elinewidth=2.4,
                capsize=5,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=1.0,
                zorder=7,
                label=f"LT2: {fit.x_star:.1f} ± {fit.ci_half_width:.1f} W",
            )
            info_text = (
                f"LT2 = {fit.x_star:.1f} W\n"
                f"{interval_label}: [{fit.ci_low:.1f}, {fit.ci_high:.1f}] W\n"
                f"Width = {fit.ci_width:.1f} W  |  SE = {fit.se_x_star:.1f} W\n"
                f"Welch–Satterthwaite ν_eff = {fit.dof_eff:.2f} (t = {fit.t_crit:.2f})"
            )
            ax.text(
                0.025,
                0.56,
                info_text,
                transform=ax.transAxes,
                fontsize=9.2 if created_fig else 8.2,
                verticalalignment="top",
                bbox={"boxstyle": "round,pad=0.40", "facecolor": "#F8FAFC", "edgecolor": PALETTE["lt2"], "alpha": 0.94},
            )

        ax.set_title(
            title or f"Piecewise {fit.method.upper()} Fit & LT2 Uncertainty ({interval_label})",
            pad=10,
        )
        ax.set_xlabel("Mechanical Power (W)")
        ax.set_ylabel("Blood Lactate (mmol/L)")
        ax.set_ylim(0.0, float(np.max(l_obs)) * 1.18)
        _despine(ax)
        ax.legend(loc="upper left", fontsize=9.0)
        if created_fig:
            fig.tight_layout()
        return fig


def plot_interval_comparison_mpl(
    data: StepTestData,
    fit_1sigma_meas: PiecewiseFitResult,
    fit_95_meas: PiecewiseFitResult,
    fit_95_lof: PiecewiseFitResult,
    athlete: AthleteProfile | None = None,
    figsize: tuple[float, float] = (14.2, 4.8),
) -> Figure:
    """Three-panel slide figure showing how naive error bars hide true uncertainty."""
    with _mpl_slide_style():
        fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
        specs = [
            (axes[0], fit_1sigma_meas, "A. Naive: ±1σ, Pure Measurement\n(Ignores Small-Sample t & Curvature)"),
            (axes[1], fit_95_meas, "B. 95% Student-t, Pure Measurement\n(Accounts for Small Sample Only)"),
            (axes[2], fit_95_lof, "C. Honest: 95% Student-t + Lack-of-Fit\n(Full Uncertainty Including Curvature)"),
        ]
        for idx, (ax, fit, panel_title) in enumerate(specs):
            plot_piecewise_fit_mpl(
                data=data,
                fit=fit,
                athlete=athlete,
                show_true_curve=True,
                show_error_bars=True,
                title=panel_title,
                ax=ax,
            )
            if idx > 0:
                ax.set_ylabel("")
        fig.suptitle("Why Honest Statistical Assumptions Multiply Reported LT2 Uncertainty", fontsize=14.5, fontweight="bold", y=1.03)
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Stage 4: Cut-Point Sensitivity ("Researcher Degrees of Freedom")
# ---------------------------------------------------------------------------


def plot_split_sensitivity_plotly(
    splits: list[PiecewiseFitResult],
    best_split_idx: int,
    powers: np.ndarray,
) -> go.Figure:
    """Two-panel Plotly chart: LT2 + CI across all valid splits, and total chi-squared."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("LT2 Power & Uncertainty vs. Split Point", "Goodness of Fit (Total Weighted χ²)"),
        horizontal_spacing=0.12,
    )

    labels = [
        f"k={s.split_idx} ({s.line1.n_points}+{s.line2.n_points} pts, ≤{powers[s.split_idx - 1]:.0f} W)"
        for s in splits
    ]

    for s, lbl in zip(splits, labels):
        is_best = s.split_idx == best_split_idx
        color = PALETTE["lt2"] if is_best else PALETTE["line1"]
        if s.valid and np.isfinite(s.x_star):
            fig.add_trace(
                go.Scatter(
                    x=[s.x_star],
                    y=[lbl],
                    mode="markers",
                    marker={"color": color, "size": 12 if is_best else 9, "symbol": "diamond" if is_best else "circle"},
                    error_x={"type": "data", "array": [s.ci_half_width], "visible": True, "color": color, "thickness": 2.4 if is_best else 1.8},
                    name="Auto-Cut (min χ²)" if is_best else "Alternative Split",
                    showlegend=False,
                    hovertemplate=(
                        f"{lbl}<br>LT2: {s.x_star:.1f} ± {s.ci_half_width:.1f} W<br>"
                        f"ν_eff: {s.dof_eff:.2f} | χ²: {s.total_sum_square:.2f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Bar(
                x=[s.total_sum_square],
                y=[lbl],
                orientation="h",
                marker_color=PALETTE["lt2"] if is_best else "#94A3B8",
                showlegend=False,
                hovertemplate=f"{lbl}<br>Total χ²: {s.total_sum_square:.2f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title={"text": "Researcher Degrees of Freedom: Shifting the Cut Point by One Stage", "x": 0.02, "font": {"size": 17}},
        template="plotly_white",
        height=440,
        margin={"l": 165, "r": 25, "t": 70, "b": 55},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_xaxes(title_text="Estimated LT2 Power (W)", row=1, col=1, gridcolor=PALETTE["light_grid"])
    fig.update_xaxes(title_text="Total Weighted Residual χ²", row=1, col=2, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=1, col=2)
    return fig


def plot_split_sensitivity_mpl(
    splits: list[PiecewiseFitResult],
    best_split_idx: int,
    powers: np.ndarray,
    figsize: tuple[float, float] = (11.5, 4.8),
) -> Figure:
    """Publication-ready two-panel cut-point sensitivity figure."""
    with _mpl_slide_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})

        y_pos = np.arange(len(splits))
        labels = [
            f"Split k={s.split_idx} ({s.line1.n_points}+{s.line2.n_points} pts)\n≤{powers[s.split_idx - 1]:.0f} W | ≥{powers[s.split_idx]:.0f} W"
            for s in splits
        ]

        for idx, s in enumerate(splits):
            is_best = s.split_idx == best_split_idx
            color = PALETTE["lt2"] if is_best else PALETTE["line1"]
            if s.valid and np.isfinite(s.x_star):
                ax1.errorbar(
                    [s.x_star],
                    [idx],
                    xerr=[s.ci_half_width],
                    fmt="D" if is_best else "o",
                    color=color,
                    ecolor=color,
                    elinewidth=2.5 if is_best else 1.8,
                    capsize=4,
                    markersize=8 if is_best else 6.5,
                    label="Auto-Cut (min χ²)" if is_best else None,
                )
                ax1.text(
                    s.x_star,
                    idx - 0.28,
                    f"{s.x_star:.1f} ± {s.ci_half_width:.1f} W (ν={s.dof_eff:.1f})",
                    ha="center",
                    fontsize=8.8,
                    fontweight="bold" if is_best else "normal",
                    color=color,
                )

            ax2.barh(
                idx,
                s.total_sum_square,
                height=0.55,
                color=PALETTE["lt2"] if is_best else "#94A3B8",
                alpha=0.9 if is_best else 0.7,
            )
            ax2.text(
                s.total_sum_square + max(0.3, 0.02 * max(x.total_sum_square for x in splits)),
                idx,
                f"{s.total_sum_square:.1f}",
                va="center",
                fontsize=9.2,
                fontweight="bold" if is_best else "normal",
            )

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels, fontsize=9.5)
        ax1.invert_yaxis()
        ax1.set_title("A. Estimated LT2 & Confidence Interval")
        ax1.set_xlabel("Estimated LT2 Power (W)")
        _despine(ax1)
        ax1.legend(loc="lower left")

        ax2.set_title("B. Total Weighted Residual χ²")
        ax2.set_xlabel("Total χ² (Lower = Better Fit)")
        ax2.set_xlim(right=max(x.total_sum_square for x in splits) * 1.18)
        _despine(ax2)

        fig.suptitle("Cut-Point Sensitivity: Moving One Stage Shifts LT2 Dramatically", fontsize=14.0, fontweight="bold", y=1.02)
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Stage 5: Monte Carlo LT2 Distribution & Degenerate Draw Audit
# ---------------------------------------------------------------------------


def plot_lt2_monte_carlo_plotly(
    mc_fixed: LT2MonteCarloResult,
    mc_auto: LT2MonteCarloResult | None = None,
    single_fit: PiecewiseFitResult | None = None,
) -> go.Figure:
    """Interactive Plotly histogram comparing empirical Monte Carlo LT2 spread vs single-test CI."""
    fig = go.Figure()

    if mc_fixed.n_valid > 0:
        fig.add_trace(
            go.Histogram(
                x=mc_fixed.lt2_powers,
                nbinsx=35,
                histnorm="probability density",
                marker_color=_hex_to_rgba(PALETTE["line1"], 0.55),
                marker_line_color=PALETTE["line1"],
                marker_line_width=1.0,
                name=f"Fixed Split MC (95% width: {mc_fixed.width_95:.1f} W)",
            )
        )
        fig.add_vline(x=mc_fixed.ci_95_low, line_dash="dash", line_color=PALETTE["line1"], line_width=2)
        fig.add_vline(x=mc_fixed.ci_95_high, line_dash="dash", line_color=PALETTE["line1"], line_width=2)

    if mc_auto is not None and mc_auto.n_valid > 0:
        fig.add_trace(
            go.Histogram(
                x=mc_auto.lt2_powers,
                nbinsx=35,
                histnorm="probability density",
                marker_color=_hex_to_rgba(PALETTE["line2"], 0.42),
                marker_line_color=PALETTE["line2"],
                marker_line_width=1.0,
                name=f"Auto-Cut MC (95% width: {mc_auto.width_95:.1f} W)",
            )
        )
        fig.add_vline(x=mc_auto.ci_95_low, line_dash="dot", line_color=PALETTE["line2"], line_width=2)
        fig.add_vline(x=mc_auto.ci_95_high, line_dash="dot", line_color=PALETTE["line2"], line_width=2)

    if single_fit is not None and single_fit.valid and np.isfinite(single_fit.x_star):
        fig.add_vrect(
            x0=single_fit.ci_low,
            x1=single_fit.ci_high,
            fillcolor=_hex_to_rgba(PALETTE["lt2"], 0.12),
            line_width=0,
            annotation_text=f"Single-Test Analytical CI ({single_fit.ci_width:.1f} W)",
            annotation_position="top left",
            annotation_font={"color": PALETTE["lt2"]},
        )

    fig.update_layout(barmode="overlay")
    _base_plotly_layout(
        fig,
        f"Monte Carlo Test-Retest Distribution of LT2 (N={mc_fixed.n_total})",
        "Estimated LT2 Power (W)",
        "Probability Density",
        height=460,
    )
    return fig


def plot_lt2_monte_carlo_mpl(
    mc_fixed: LT2MonteCarloResult,
    mc_auto: LT2MonteCarloResult | None = None,
    single_fit: PiecewiseFitResult | None = None,
    figsize: tuple[float, float] = (10.5, 5.4),
) -> Figure:
    """Publication-ready Matplotlib Monte Carlo LT2 figure with degenerate draw audit box."""
    with _mpl_slide_style():
        fig, ax = plt.subplots(figsize=figsize)

        if mc_fixed.n_valid > 0:
            ax.hist(
                mc_fixed.lt2_powers,
                bins=32,
                density=True,
                color=PALETTE["line1"],
                alpha=0.50,
                edgecolor=PALETTE["line1"],
                linewidth=0.9,
                label=f"Fixed Split (95% range: {mc_fixed.width_95:.1f} W, SD={mc_fixed.sd:.1f} W)",
            )
            ax.axvline(mc_fixed.ci_95_low, color=PALETTE["line1"], linestyle="--", lw=1.8)
            ax.axvline(mc_fixed.ci_95_high, color=PALETTE["line1"], linestyle="--", lw=1.8)

        if mc_auto is not None and mc_auto.n_valid > 0:
            ax.hist(
                mc_auto.lt2_powers,
                bins=32,
                density=True,
                color=PALETTE["line2"],
                alpha=0.38,
                edgecolor=PALETTE["line2"],
                linewidth=0.9,
                label=f"Auto-Cut per Draw (95% range: {mc_auto.width_95:.1f} W, SD={mc_auto.sd:.1f} W)",
            )
            ax.axvline(mc_auto.ci_95_low, color=PALETTE["line2"], linestyle=":", lw=2.0)
            ax.axvline(mc_auto.ci_95_high, color=PALETTE["line2"], linestyle=":", lw=2.0)

        if single_fit is not None and single_fit.valid and np.isfinite(single_fit.x_star):
            ax.axvspan(
                single_fit.ci_low,
                single_fit.ci_high,
                color=PALETTE["lt2"],
                alpha=0.12,
                label=f"Single-Test Analytical CI (width: {single_fit.ci_width:.1f} W)",
            )

        audit_lines = [
            f"Fixed Split (N={mc_fixed.n_total}): {mc_fixed.n_valid} valid, {mc_fixed.n_degenerate_total} degenerate",
            f"  (m1≥m2: {mc_fixed.n_degenerate_slope}, out-of-range: {mc_fixed.n_degenerate_out_of_range}, err: {mc_fixed.n_degenerate_fit_error})",
        ]
        if mc_auto is not None:
            audit_lines.extend(
                [
                    f"Auto-Cut (N={mc_auto.n_total}): {mc_auto.n_valid} valid, {mc_auto.n_degenerate_total} degenerate",
                    f"  (m1≥m2: {mc_auto.n_degenerate_slope}, out-of-range: {mc_auto.n_degenerate_out_of_range}, err: {mc_auto.n_degenerate_fit_error})",
                ]
            )

        ax.text(
            0.02,
            0.96,
            "\n".join(audit_lines),
            transform=ax.transAxes,
            fontsize=9.0,
            verticalalignment="top",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.94},
        )

        ax.set_title("Monte Carlo Reality Check: Test-Retest LT2 Spread & Model-Selection Uncertainty", pad=12)
        ax.set_xlabel("Estimated LT2 Power (W)")
        ax.set_ylabel("Probability Density")
        _despine(ax)
        ax.legend(loc="upper right", fontsize=9.2)
        fig.tight_layout()
        return fig


def plot_protocol_comparison_mpl(
    data_a: StepTestData,
    fit_a: PiecewiseFitResult,
    mc_a: LT2MonteCarloResult,
    label_a: str,
    data_b: StepTestData,
    fit_b: PiecewiseFitResult,
    mc_b: LT2MonteCarloResult,
    label_b: str,
    athlete: AthleteProfile,
    figsize: tuple[float, float] = (12.2, 5.4),
) -> Figure:
    """Two-panel comparison of two step-test protocols (e.g., 1-min/20 W vs. 3-min/30 W)."""
    with _mpl_slide_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Panel A: Both protocols sampled on the same athlete curve
        p_lo = min(float(np.min(data_a.power_target)), float(np.min(data_b.power_target))) - 10.0
        p_hi = max(float(np.max(data_a.power_target)), float(np.max(data_b.power_target))) + 10.0
        p_grid = np.linspace(p_lo, p_hi, 300)
        ax1.plot(p_grid, athlete.true_lactate(p_grid), color=PALETTE["true_curve"], ls="--", lw=2.2, label="True Smooth Curve")
        ax1.errorbar(
            data_a.power_obs, data_a.lac_obs, xerr=data_a.power_sd, yerr=data_a.lac_sd,
            fmt="o", color=PALETTE["navy"], capsize=2.5, ms=5.5, alpha=0.85,
            label=f"{label_a} ({len(data_a.power_obs)} pts; LT2 = {fit_a.x_star:.0f} ± {fit_a.ci_half_width:.0f} W)",
        )
        ax1.errorbar(
            data_b.power_obs, data_b.lac_obs, xerr=data_b.power_sd, yerr=data_b.lac_sd,
            fmt="s", color=PALETTE["crimson"], capsize=2.5, ms=5.5, alpha=0.85,
            label=f"{label_b} ({len(data_b.power_obs)} pts; LT2 = {fit_b.x_star:.0f} ± {fit_b.ci_half_width:.0f} W)",
        )
        ax1.set_xlabel("Power (W)")
        ax1.set_ylabel("Blood Lactate (mmol/L)")
        ax1.set_ylim(bottom=0)
        ax1.set_title("A. Same Athlete Sampled Under Two Protocols", pad=10)
        ax1.legend(loc="upper left", fontsize=8.8)
        _despine(ax1)

        # Panel B: Monte Carlo Auto-Cut LT2 distributions
        if mc_a.n_valid > 0:
            ax2.hist(
                mc_a.lt2_powers, bins=28, density=True, color=PALETTE["navy"], alpha=0.45,
                edgecolor=PALETTE["navy"], lw=0.9,
                label=f"{label_a}: Mean {mc_a.mean:.0f} W | 95% Width {mc_a.width_95:.0f} W",
            )
        if mc_b.n_valid > 0:
            ax2.hist(
                mc_b.lt2_powers, bins=28, density=True, color=PALETTE["crimson"], alpha=0.40,
                edgecolor=PALETTE["crimson"], lw=0.9,
                label=f"{label_b}: Mean {mc_b.mean:.0f} W | 95% Width {mc_b.width_95:.0f} W",
            )
        ax2.set_xlabel("Auto-Cut Estimated LT2 Power (W)")
        ax2.set_ylabel("Probability Density")
        ax2.set_title(f"B. Monte Carlo LT2 Spread (n = {mc_a.n_total} re-tests)", pad=10)
        ax2.legend(loc="upper right", fontsize=8.8)
        _despine(ax2)

        fig.suptitle(
            "Protocol Sensitivity: Step Resolution & Sample Count Change Both LT2 Location and Spread",
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Module 1 v2 — Part A: Time-Axis + Synced Power Staircase Plots
# ---------------------------------------------------------------------------


def _add_power_staircase_plotly(
    fig: go.Figure,
    protocol: StepProtocol,
    data: StepTestData | None = None,
    show_ergometer_band: bool = True,
    row: int = 2,
) -> None:
    """Add synced ergometer Power (W) staircase to bottom subplot row."""
    t_s, p_target_stair = protocol.staircase_trace()
    t_min = t_s / 60.0

    if show_ergometer_band and data is not None and data.power_actual is not None:
        _, p_act_stair = protocol.staircase_trace(data.power_actual)
        fig.add_trace(
            go.Scatter(
                x=t_min,
                y=p_act_stair,
                mode="lines",
                line={"color": PALETTE["crimson"], "width": 1.6, "dash": "dot"},
                name="Actual Delivered Ergometer Power",
                hovertemplate="Time: %{x:.2f} min<br>Delivered: %{y:.1f} W<extra></extra>",
            ),
            row=row,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=t_min,
            y=p_target_stair,
            mode="lines",
            fill="tozeroy",
            fillcolor=_hex_to_rgba(PALETTE["navy"], 0.10),
            line={"color": PALETTE["navy"], "width": 2.2},
            name="Nominal Target Power Staircase",
            hovertemplate="Time: %{x:.2f} min<br>Target: %{y:.0f} W<extra></extra>",
        ),
        row=row,
        col=1,
    )


def plot_step_test_time_plotly(
    data: StepTestData,
    athlete: AthleteProfile,
    protocol: StepProtocol,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    ghost_runs: list[StepTestData] | None = None,
    title: str = "Lactate Step Test on Time Axis + Synced Power Staircase",
) -> go.Figure:
    """Dual-panel Plotly plot: Blood Lactate vs. Time (top) + Power staircase (bottom)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.70, 0.30],
    )

    if ghost_runs:
        for i, run in enumerate(ghost_runs):
            fig.add_trace(
                go.Scatter(
                    x=run.stage_time_obs_s / 60.0,
                    y=run.lac_obs,
                    mode="markers+lines",
                    line={"color": _hex_to_rgba(PALETTE["slate"], 0.24), "width": 1.1},
                    marker={"color": _hex_to_rgba(PALETTE["slate"], 0.28), "size": 5},
                    name=f"Repeated Tests (n={len(ghost_runs)})" if i == 0 else None,
                    showlegend=(i == 0),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    if show_true_curve:
        p_grid = np.linspace(protocol.min_power, protocol.max_power, 260)
        t_grid_min = np.asarray(protocol.power_to_time_s(p_grid), dtype=float) / 60.0
        fig.add_trace(
            go.Scatter(
                x=t_grid_min,
                y=athlete.true_lactate(p_grid),
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.6, "dash": "dash"},
                name="Static True Curve L_true(P)",
                hovertemplate="Time: %{x:.2f} min<br>True Lactate: %{y:.2f} mmol/L<extra></extra>",
            ),
            row=1,
            col=1,
        )

    t_obs_min = data.stage_time_obs_s / 60.0
    t_sd_min = data.stage_time_sd_s / 60.0

    fig.add_trace(
        go.Scatter(
            x=t_obs_min,
            y=data.lac_obs,
            mode="markers",
            marker={"color": PALETTE["obs_points"], "size": 9.5, "line": {"color": "#FFFFFF", "width": 1.5}},
            error_x={
                "type": "data",
                "array": t_sd_min,
                "visible": show_error_bars and bool(np.any(t_sd_min > 0)),
                "color": PALETTE["obs_points"],
                "thickness": 1.4,
            },
            error_y={
                "type": "data",
                "array": data.lac_sd,
                "visible": show_error_bars,
                "color": PALETTE["obs_points"],
                "thickness": 1.4,
            },
            customdata=np.column_stack([data.power_target, data.stage_power_actual, data.stage_time_obs_s]),
            name="Measured Stages (±1σ Meter & Timing)",
            hovertemplate=(
                "Time: %{x:.2f} min (%{customdata[2]:.0f} s)<br>"
                "Target / Actual Power: %{customdata[0]:.0f} / %{customdata[1]:.1f} W<br>"
                "Measured Lactate: %{y:.2f} mmol/L<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    _add_power_staircase_plotly(fig, protocol, data=data, show_ergometer_band=show_error_bars, row=2)

    fig.update_layout(
        title={"text": title, "x": 0.02, "font": {"size": 16.5}},
        template="plotly_white",
        height=540,
        margin={"l": 65, "r": 30, "t": 68, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        hovermode="closest",
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_yaxes(title_text="Blood Lactate (mmol/L)", rangemode="tozero", gridcolor=PALETTE["light_grid"], row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(title_text=f"Test Time (min) — {protocol.step_duration_s:.0f} s ({protocol.step_duration_min:.1f} min) steps", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(gridcolor=PALETTE["light_grid"], row=1, col=1)
    return fig


def plot_step_test_time_mpl(
    data: StepTestData,
    athlete: AthleteProfile,
    protocol: StepProtocol,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    ghost_runs: list[StepTestData] | None = None,
    title: str = "Lactate Step Test on Time Axis + Synced Ergometer Power Staircase",
    figsize: tuple[float, float] = (9.6, 6.0),
) -> Figure:
    """Publication-ready dual-panel Matplotlib Time + Power staircase step-test figure."""
    with _mpl_slide_style():
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.10}
        )

        if ghost_runs:
            for i, run in enumerate(ghost_runs):
                ax1.plot(
                    run.stage_time_obs_s / 60.0,
                    run.lac_obs,
                    "-o",
                    color=PALETTE["slate"],
                    alpha=0.22,
                    lw=1.0,
                    ms=3.5,
                    label=f"Repeated Tests (n={len(ghost_runs)})" if i == 0 else None,
                    zorder=1,
                )

        if show_true_curve:
            p_grid = np.linspace(protocol.min_power, protocol.max_power, 260)
            t_grid_min = np.asarray(protocol.power_to_time_s(p_grid), dtype=float) / 60.0
            ax1.plot(
                t_grid_min,
                athlete.true_lactate(p_grid),
                "--",
                color=PALETTE["true_curve"],
                lw=2.2,
                label="Static True Curve L_true(P)",
                zorder=2,
            )

        t_obs_min = data.stage_time_obs_s / 60.0
        t_sd_min = data.stage_time_sd_s / 60.0
        if show_error_bars:
            ax1.errorbar(
                t_obs_min,
                data.lac_obs,
                xerr=t_sd_min if np.any(t_sd_min > 0) else None,
                yerr=data.lac_sd,
                fmt="o",
                color=PALETTE["obs_points"],
                ecolor=PALETTE["obs_points"],
                elinewidth=1.2,
                capsize=2.8,
                ms=6.8,
                markeredgecolor="white",
                markeredgewidth=0.9,
                label="Observed Stages (±1σ Meter & Timing)",
                zorder=4,
            )
        else:
            ax1.scatter(
                t_obs_min,
                data.lac_obs,
                s=52,
                color=PALETTE["obs_points"],
                edgecolors="white",
                zorder=4,
                label="Observed Stages",
            )

        ax1.set_title(title, pad=10)
        ax1.set_ylabel("Blood Lactate (mmol/L)")
        ax1.set_ylim(bottom=0.0)
        ax1.legend(loc="upper left", fontsize=9.0)
        _despine(ax1)

        t_s, p_stair = protocol.staircase_trace()
        ax2.fill_between(t_s / 60.0, 0, p_stair, color=PALETTE["navy"], alpha=0.10)
        ax2.plot(t_s / 60.0, p_stair, color=PALETTE["navy"], lw=2.0, label="Target Power")
        if show_error_bars and data.power_actual is not None:
            _, p_act_stair = protocol.staircase_trace(data.power_actual)
            ax2.plot(t_s / 60.0, p_act_stair, color=PALETTE["crimson"], ls=":", lw=1.6, label="Delivered Power (±Ergometer)")
        ax2.set_ylabel("Power (W)")
        ax2.set_xlabel(f"Test Time (min) — {protocol.step_duration_s:.0f} s ({protocol.step_duration_min:.1f} min) steps")
        ax2.set_ylim(bottom=0.0, top=protocol.max_power * 1.12)
        ax2.legend(loc="upper left", fontsize=8.5)
        _despine(ax2)

        fig.align_ylabels([ax1, ax2])
        fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.10, hspace=0.10)
        return fig


def plot_lt1_time_plotly(
    data: StepTestData,
    athlete: AthleteProfile,
    protocol: StepProtocol,
    estimates: dict[str, LT1Estimate],
    show_true_curve: bool = True,
) -> go.Figure:
    """Dual-panel Time + Power staircase view of LT1 criterion disagreement on one noisy test."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.70, 0.30],
    )

    if show_true_curve:
        p_grid = np.linspace(protocol.min_power, protocol.max_power, 260)
        t_grid_min = np.asarray(protocol.power_to_time_s(p_grid), dtype=float) / 60.0
        fig.add_trace(
            go.Scatter(
                x=t_grid_min,
                y=athlete.true_lactate(p_grid),
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.2, "dash": "dash"},
                name="Static True Curve",
            ),
            row=1,
            col=1,
        )

    t_obs_min = data.stage_time_obs_s / 60.0
    fig.add_trace(
        go.Scatter(
            x=t_obs_min,
            y=data.lac_obs,
            mode="lines+markers",
            line={"color": _hex_to_rgba(PALETTE["obs_points"], 0.45), "width": 1.8},
            marker={"color": PALETTE["obs_points"], "size": 8},
            error_y={"type": "data", "array": data.lac_sd, "visible": True, "thickness": 1.1},
            name="Observed Stages",
        ),
        row=1,
        col=1,
    )

    for method, est in estimates.items():
        if not est.valid or est.power is None or est.lactate is None:
            continue
        color = LT1_COLORS.get(method, PALETTE["amber"])
        t_est_min = float(protocol.power_to_time_s(est.power)) / 60.0
        fig.add_vline(x=t_est_min, line_width=2.0, line_dash="dot", line_color=color)
        fig.add_trace(
            go.Scatter(
                x=[t_est_min],
                y=[est.lactate],
                mode="markers",
                marker={"color": color, "size": 12.5, "symbol": "star", "line": {"color": "#FFFFFF", "width": 1.2}},
                name=f"{est.label}: {est.power:.0f} W ({t_est_min:.1f} min)",
                hovertemplate=(
                    f"{est.label}<br>LT1 Power: {est.power:.1f} W<br>"
                    f"Time: {t_est_min:.2f} min<br>Lactate: %{{y:.2f}} mmol/L<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    _add_power_staircase_plotly(fig, protocol, data=data, show_ergometer_band=False, row=2)

    fig.update_layout(
        title={"text": "LT1 Detection on Time Axis + Power Staircase (Single Noisy Step Test)", "x": 0.02, "font": {"size": 16.5}},
        template="plotly_white",
        height=520,
        margin={"l": 65, "r": 30, "t": 68, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        hovermode="closest",
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_yaxes(title_text="Blood Lactate (mmol/L)", rangemode="tozero", gridcolor=PALETTE["light_grid"], row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(title_text="Test Time (min)", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(gridcolor=PALETTE["light_grid"], row=1, col=1)
    return fig


def _segment_grids_for_ranges(
    data: StepTestData, fit: PiecewiseFitResult
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Power plotting grids for Line 1 and Line 2 supporting arbitrary index ranges."""
    p_obs = data.power_obs
    s1 = fit.seg1_slice
    s2 = fit.seg2_slice
    p1 = p_obs[s1]
    p2 = p_obs[s2]
    x_min = float(np.min(p_obs))
    x_max = float(np.max(p_obs))
    x1_lo, x1_hi = float(np.min(p1)), float(np.max(p1))
    x2_lo, x2_hi = float(np.min(p2)), float(np.max(p2))

    if fit.valid and np.isfinite(fit.x_star):
        g1_hi = min(x_max, max(x1_hi, fit.x_star) + 25.0)
        g2_lo = max(x_min, min(x2_lo, fit.x_star) - 25.0)
    else:
        g1_hi = min(x_max, x1_hi + 25.0)
        g2_lo = max(x_min, x2_lo - 25.0)

    return np.linspace(max(x_min - 5.0, x1_lo - 5.0), g1_hi, 120), np.linspace(g2_lo, min(x_max + 5.0, x2_hi + 5.0), 120)


def plot_piecewise_time_plotly(
    data: StepTestData,
    fit: PiecewiseFitResult,
    protocol: StepProtocol,
    athlete: AthleteProfile | None = None,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    fan_fits: tuple[PiecewiseFitResult, ...] | None = None,
    title: str | None = None,
) -> go.Figure:
    """Dual-panel Time + synced Power staircase piecewise linear fit with 95% CI bands & optional MC fan."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.72, 0.28],
    )
    interval_label = "95% Student-t CI" if fit.interval_mode == "95ci" else "±1σ Band"
    if title is None:
        title = f"Piecewise {fit.method.upper()} Fit on Time + Power Axis ({interval_label})"

    if show_true_curve and athlete is not None:
        p_grid = np.linspace(protocol.min_power, protocol.max_power, 260)
        t_grid_min = np.asarray(protocol.power_to_time_s(p_grid), dtype=float) / 60.0
        fig.add_trace(
            go.Scatter(
                x=t_grid_min,
                y=athlete.true_lactate(p_grid),
                mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.0, "dash": "dash"},
                name="Static True Curve",
            ),
            row=1,
            col=1,
        )

    grid1_p, grid2_p = _segment_grids_for_ranges(data, fit)
    grid1_t = np.asarray(protocol.power_to_time_s(grid1_p), dtype=float) / 60.0
    grid2_t = np.asarray(protocol.power_to_time_s(grid2_p), dtype=float) / 60.0

    # Optional Monte Carlo fan of piecewise fits
    if fan_fits:
        for i, ff in enumerate(fan_fits[:35]):
            if not ff.valid or not np.isfinite(ff.x_star):
                continue
            g1_f = np.linspace(protocol.min_power, min(protocol.max_power, ff.x_star + 10.0), 40)
            g2_f = np.linspace(max(protocol.min_power, ff.x_star - 10.0), protocol.max_power, 40)
            fig.add_trace(
                go.Scatter(
                    x=np.asarray(protocol.power_to_time_s(g1_f), dtype=float) / 60.0,
                    y=ff.line1.predict(g1_f),
                    mode="lines",
                    line={"color": _hex_to_rgba(PALETTE["line1"], 0.14), "width": 1.0},
                    name="MC Repeated Line 1 Fits" if i == 0 else None,
                    showlegend=(i == 0),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=np.asarray(protocol.power_to_time_s(g2_f), dtype=float) / 60.0,
                    y=ff.line2.predict(g2_f),
                    mode="lines",
                    line={"color": _hex_to_rgba(PALETTE["line2"], 0.14), "width": 1.0},
                    name="MC Repeated Line 2 Fits" if i == 0 else None,
                    showlegend=(i == 0),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    y1_hat, _, y1_lo, y1_hi = fit.line1.predict_band(grid1_p)
    y2_hat, _, y2_lo, y2_hi = fit.line2.predict_band(grid2_p)

    # Line 1 band + line
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([grid1_t, grid1_t[::-1]]),
            y=np.concatenate([y1_hi, y1_lo[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(PALETTE["line1"], 0.18),
            line={"color": "rgba(255,255,255,0)"},
            name=f"Line 1 {interval_label} (dof={fit.line1.dof})",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=grid1_t,
            y=y1_hat,
            mode="lines",
            line={"color": PALETTE["line1"], "width": 2.8},
            name=f"Line 1 (n={fit.line1.n_points})",
        ),
        row=1,
        col=1,
    )

    # Line 2 band + line
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([grid2_t, grid2_t[::-1]]),
            y=np.concatenate([y2_hi, y2_lo[::-1]]),
            fill="toself",
            fillcolor=_hex_to_rgba(PALETTE["line2"], 0.18),
            line={"color": "rgba(255,255,255,0)"},
            name=f"Line 2 {interval_label} (dof={fit.line2.dof})",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=grid2_t,
            y=y2_hat,
            mode="lines",
            line={"color": PALETTE["line2"], "width": 2.8},
            name=f"Line 2 (n={fit.line2.n_points})",
        ),
        row=1,
        col=1,
    )

    # Identify segment membership for all stages
    n_pts = len(data.power_obs)
    in_s1 = np.zeros(n_pts, dtype=bool)
    in_s2 = np.zeros(n_pts, dtype=bool)
    in_s1[fit.seg1_slice] = True
    in_s2[fit.seg2_slice] = True
    excluded = ~(in_s1 | in_s2)

    t_obs_min = data.stage_time_obs_s / 60.0
    t_sd_min = data.stage_time_sd_s / 60.0

    if np.any(excluded):
        fig.add_trace(
            go.Scatter(
                x=t_obs_min[excluded],
                y=data.lac_obs[excluded],
                mode="markers",
                marker={"color": "#FFFFFF", "size": 8.5, "line": {"color": PALETTE["slate"], "width": 2.0}},
                name="Excluded Stage(s)",
            ),
            row=1,
            col=1,
        )

    for mask, color, seg_name in [
        (in_s1, PALETTE["line1"], "Line 1 Points"),
        (in_s2, PALETTE["line2"], "Line 2 Points"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=t_obs_min[mask],
                y=data.lac_obs[mask],
                mode="markers",
                marker={"color": color, "size": 9, "line": {"color": "#FFFFFF", "width": 1.5}},
                error_x={
                    "type": "data",
                    "array": t_sd_min[mask],
                    "visible": show_error_bars and bool(np.any(t_sd_min > 0)),
                    "color": color,
                    "thickness": 1.3,
                },
                error_y={"type": "data", "array": data.lac_sd[mask], "visible": show_error_bars, "color": color, "thickness": 1.3},
                name=seg_name,
            ),
            row=1,
            col=1,
        )

    if fit.valid and np.isfinite(fit.x_star):
        t_star = float(protocol.power_to_time_s(fit.x_star)) / 60.0
        t_lo = float(protocol.power_to_time_s(fit.ci_low)) / 60.0
        t_hi = float(protocol.power_to_time_s(fit.ci_high)) / 60.0
        t_hw = 0.5 * (t_hi - t_lo)
        fig.add_vrect(
            x0=t_lo,
            x1=t_hi,
            fillcolor=_hex_to_rgba(PALETTE["lt2"], 0.14),
            line_width=0,
            annotation_text=f"LTP2: {fit.x_star:.1f} ± {fit.ci_half_width:.1f} W",
            annotation_position="top",
            annotation_font={"color": PALETTE["lt2"], "size": 12.5},
            row=1,
            col=1,
        )
        fig.add_vrect(x0=t_lo, x1=t_hi, fillcolor=_hex_to_rgba(PALETTE["lt2"], 0.14), line_width=0, row=2, col=1)
        fig.add_vline(x=t_star, line_width=2.0, line_dash="dot", line_color=PALETTE["lt2"])
        fig.add_trace(
            go.Scatter(
                x=[t_star],
                y=[fit.y_star],
                mode="markers",
                marker={"color": PALETTE["lt2"], "size": 13, "symbol": "diamond", "line": {"color": "#FFFFFF", "width": 1.5}},
                error_x={"type": "data", "array": [t_hw], "visible": True, "color": PALETTE["lt2"], "thickness": 2.4},
                name=f"LTP2: {fit.x_star:.1f} ± {fit.ci_half_width:.1f} W ({t_star:.1f} min)",
                hovertemplate=(
                    f"LTP2 Power: {fit.x_star:.1f} W (CI [{fit.ci_low:.1f}, {fit.ci_high:.1f}] W)<br>"
                    f"Time: {t_star:.2f} min | SE: {fit.se_x_star:.1f} W | ν_eff: {fit.dof_eff:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    _add_power_staircase_plotly(fig, protocol, data=data, show_ergometer_band=False, row=2)

    fig.update_layout(
        title={"text": title, "x": 0.02, "font": {"size": 16.5}},
        template="plotly_white",
        height=560,
        margin={"l": 65, "r": 30, "t": 68, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        hovermode="closest",
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    y_top = float(np.max(data.lac_obs)) * 1.18
    fig.update_yaxes(title_text="Blood Lactate (mmol/L)", range=[0.0, y_top], gridcolor=PALETTE["light_grid"], row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(title_text=f"Test Time (min) — {protocol.step_duration_s:.0f} s steps", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(gridcolor=PALETTE["light_grid"], row=1, col=1)
    return fig


def plot_piecewise_time_mpl(
    data: StepTestData,
    fit: PiecewiseFitResult,
    protocol: StepProtocol,
    athlete: AthleteProfile | None = None,
    show_true_curve: bool = True,
    show_error_bars: bool = True,
    fan_fits: tuple[PiecewiseFitResult, ...] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (9.8, 6.2),
) -> Figure:
    """Publication-ready dual-panel Time + Power staircase piecewise linear fit figure."""
    with _mpl_slide_style():
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2.5, 1.0], "hspace": 0.10}
        )
        interval_label = "95% Student-t CI" if fit.interval_mode == "95ci" else "±1σ Band"

        if show_true_curve and athlete is not None:
            p_grid = np.linspace(protocol.min_power, protocol.max_power, 260)
            t_grid_min = np.asarray(protocol.power_to_time_s(p_grid), dtype=float) / 60.0
            ax1.plot(t_grid_min, athlete.true_lactate(p_grid), "--", color=PALETTE["true_curve"], lw=1.8, alpha=0.8, label="Static True Curve")

        if fan_fits:
            for i, ff in enumerate(fan_fits[:35]):
                if not ff.valid or not np.isfinite(ff.x_star):
                    continue
                g1_f = np.linspace(protocol.min_power, min(protocol.max_power, ff.x_star + 10.0), 40)
                g2_f = np.linspace(max(protocol.min_power, ff.x_star - 10.0), protocol.max_power, 40)
                ax1.plot(
                    np.asarray(protocol.power_to_time_s(g1_f), dtype=float) / 60.0,
                    ff.line1.predict(g1_f),
                    color=PALETTE["line1"],
                    alpha=0.14,
                    lw=0.9,
                    label="MC Repeated Fits" if i == 0 else None,
                )
                ax1.plot(
                    np.asarray(protocol.power_to_time_s(g2_f), dtype=float) / 60.0,
                    ff.line2.predict(g2_f),
                    color=PALETTE["line2"],
                    alpha=0.14,
                    lw=0.9,
                )

        grid1_p, grid2_p = _segment_grids_for_ranges(data, fit)
        grid1_t = np.asarray(protocol.power_to_time_s(grid1_p), dtype=float) / 60.0
        grid2_t = np.asarray(protocol.power_to_time_s(grid2_p), dtype=float) / 60.0
        y1_hat, _, y1_lo, y1_hi = fit.line1.predict_band(grid1_p)
        y2_hat, _, y2_lo, y2_hi = fit.line2.predict_band(grid2_p)

        ax1.fill_between(grid1_t, y1_lo, y1_hi, color=PALETTE["line1"], alpha=0.18)
        ax1.plot(grid1_t, y1_hat, color=PALETTE["line1"], lw=2.4, label=f"Line 1 (n={fit.line1.n_points}, dof={fit.line1.dof})")
        ax1.fill_between(grid2_t, y2_lo, y2_hi, color=PALETTE["line2"], alpha=0.18)
        ax1.plot(grid2_t, y2_hat, color=PALETTE["line2"], lw=2.4, label=f"Line 2 (n={fit.line2.n_points}, dof={fit.line2.dof})")

        n_pts = len(data.power_obs)
        in_s1 = np.zeros(n_pts, dtype=bool)
        in_s2 = np.zeros(n_pts, dtype=bool)
        in_s1[fit.seg1_slice] = True
        in_s2[fit.seg2_slice] = True
        excluded = ~(in_s1 | in_s2)
        t_obs_min = data.stage_time_obs_s / 60.0
        t_sd_min = data.stage_time_sd_s / 60.0

        if np.any(excluded):
            ax1.scatter(t_obs_min[excluded], data.lac_obs[excluded], facecolors="none", edgecolors=PALETTE["slate"], s=56, lw=1.6, label="Excluded Stage(s)")

        for mask, color in [(in_s1, PALETTE["line1"]), (in_s2, PALETTE["line2"])]:
            if show_error_bars:
                ax1.errorbar(
                    t_obs_min[mask], data.lac_obs[mask],
                    xerr=t_sd_min[mask] if np.any(t_sd_min > 0) else None,
                    yerr=data.lac_sd[mask],
                    fmt="o", color=color, ecolor=color, elinewidth=1.1, capsize=2.5, ms=6.2, markeredgecolor="white", zorder=5,
                )
            else:
                ax1.scatter(t_obs_min[mask], data.lac_obs[mask], color=color, s=50, edgecolors="white", zorder=5)

        if fit.valid and np.isfinite(fit.x_star):
            t_star = float(protocol.power_to_time_s(fit.x_star)) / 60.0
            t_lo = float(protocol.power_to_time_s(fit.ci_low)) / 60.0
            t_hi = float(protocol.power_to_time_s(fit.ci_high)) / 60.0
            ax1.axvspan(t_lo, t_hi, color=PALETTE["lt2"], alpha=0.13, zorder=1)
            ax1.axvline(t_star, color=PALETTE["lt2"], ls=":", lw=2.0, zorder=3)
            ax2.axvspan(t_lo, t_hi, color=PALETTE["lt2"], alpha=0.13, zorder=1)
            ax2.axvline(t_star, color=PALETTE["lt2"], ls=":", lw=2.0, zorder=3)
            ax1.errorbar(
                [t_star], [fit.y_star], xerr=[0.5 * (t_hi - t_lo)],
                fmt="D", color=PALETTE["lt2"], ecolor=PALETTE["lt2"], elinewidth=2.3, capsize=4.5, ms=7.8,
                markeredgecolor="white", zorder=7, label=f"LTP2: {fit.x_star:.1f} ± {fit.ci_half_width:.1f} W",
            )
            info = (
                f"LTP2 = {fit.x_star:.1f} W ({t_star:.1f} min)\n"
                f"{interval_label}: [{fit.ci_low:.1f}, {fit.ci_high:.1f}] W (width {fit.ci_width:.1f} W)\n"
                f"SE = {fit.se_x_star:.1f} W | ν_eff = {fit.dof_eff:.2f} (t = {fit.t_crit:.2f})"
            )
            ax1.text(
                0.025, 0.56, info, transform=ax1.transAxes, fontsize=8.8, va="top",
                bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": PALETTE["lt2"], "alpha": 0.94},
            )

        ax1.set_title(title or f"Piecewise {fit.method.upper()} Fit on Time + Power Axis ({interval_label})", pad=10)
        ax1.set_ylabel("Blood Lactate (mmol/L)")
        ax1.set_ylim(0.0, float(np.max(data.lac_obs)) * 1.18)
        ax1.legend(loc="upper left", fontsize=8.8)
        _despine(ax1)

        t_s, p_stair = protocol.staircase_trace()
        ax2.fill_between(t_s / 60.0, 0, p_stair, color=PALETTE["navy"], alpha=0.10)
        ax2.plot(t_s / 60.0, p_stair, color=PALETTE["navy"], lw=2.0, label="Power Staircase")
        ax2.set_ylabel("Power (W)")
        ax2.set_xlabel(f"Test Time (min) — {protocol.step_duration_s:.0f} s ({protocol.step_duration_min:.1f} min) steps")
        ax2.set_ylim(bottom=0.0, top=protocol.max_power * 1.12)
        _despine(ax2)

        fig.align_ylabels([ax1, ax2])
        fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.10, hspace=0.10)
        return fig


# ---------------------------------------------------------------------------
# Module 1 v2 — Part B: Domain-Separated Kinetics, Duration Shift & Combined MC
# ---------------------------------------------------------------------------


_DOMAIN_COLORS: dict[DomainName, str] = {
    "zone1": PALETTE["navy"],
    "zone2": PALETTE["amber"],
    "zone3": PALETTE["crimson"],
}


def plot_zone_kinetics_plotly(
    traces: dict[DomainName, ZoneStepTrace],
    step_duration_s: float = 180.0,
    time_sd_s: float = 10.0,
    show_muscle: bool = True,
) -> go.Figure:
    """B1 Top: 3-panel constant-load blood lactate traces (0–10 min) for Zone 1, Zone 2, Zone 3."""
    order: list[DomainName] = ["zone1", "zone2", "zone3"]
    titles = [f"{traces[z].label}<br>Efflux Lag τ_lag = {traces[z].tau_lag_s:.0f} s" for z in order]
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.07)

    step_min = step_duration_s / 60.0
    dt_min = time_sd_s / 60.0

    for col, z in enumerate(order, start=1):
        tr = traces[z]
        color = _DOMAIN_COLORS[z]
        t_min = tr.time_s / 60.0

        # Sampling-time uncertainty band around selected step duration
        if dt_min > 0:
            fig.add_vrect(
                x0=max(0.0, step_min - dt_min),
                x1=min(float(t_min[-1]), step_min + dt_min),
                fillcolor=_hex_to_rgba(PALETTE["gold"], 0.22),
                line_width=0,
                row=1,
                col=col,
            )
        fig.add_vline(
            x=step_min,
            line={"color": PALETTE["true_curve"], "width": 1.8, "dash": "dash"},
            annotation_text=f"{step_min:.1f} min" if col == 1 else f"{step_min:.1f}m",
            annotation_position="top right",
            row=1,
            col=col,
        )

        if tr.lac_ss_target is not None:
            fig.add_hline(
                y=tr.lac_ss_target,
                line={"color": PALETTE["forest"], "width": 1.6, "dash": "dot"},
                annotation_text=f"True SS ({tr.lac_ss_target:.2f})",
                annotation_position="bottom right",
                row=1,
                col=col,
            )

        if show_muscle:
            fig.add_trace(
                go.Scatter(
                    x=t_min,
                    y=tr.lac_muscle,
                    mode="lines",
                    line={"color": _hex_to_rgba(color, 0.45), "width": 2.0, "dash": "dash"},
                    name="Intramuscular L_muscle(t)" if col == 1 else None,
                    showlegend=(col == 1),
                    hovertemplate="Time: %{x:.2f} min<br>Muscle: %{y:.2f} mmol/L<extra></extra>",
                ),
                row=1,
                col=col,
            )

        fig.add_trace(
            go.Scatter(
                x=t_min,
                y=tr.lac_blood,
                mode="lines",
                line={"color": color, "width": 3.0},
                name="Capillary L_blood(t)" if col == 1 else None,
                showlegend=(col == 1),
                hovertemplate="Time: %{x:.2f} min<br>Capillary Blood: %{y:.2f} mmol/L<extra></extra>",
            ),
            row=1,
            col=col,
        )

        # Sample point marker at step_duration_s
        l_at_step = float(np.interp(step_duration_s, tr.time_s, tr.lac_blood))
        fig.add_trace(
            go.Scatter(
                x=[step_min],
                y=[l_at_step],
                mode="markers",
                marker={"color": color, "size": 10, "line": {"color": "#FFFFFF", "width": 1.6}},
                name="Sample at Step End" if col == 1 else None,
                showlegend=(col == 1),
                hovertemplate=f"Sample @ {step_min:.1f} min: {l_at_step:.2f} mmol/L<extra></extra>",
            ),
            row=1,
            col=col,
        )

        fig.update_xaxes(title_text="Constant-Load Time (min)", gridcolor=PALETTE["light_grid"], row=1, col=col)
        fig.update_yaxes(
            title_text="Lactate (mmol/L)" if col == 1 else "",
            rangemode="tozero",
            gridcolor=PALETTE["light_grid"],
            row=1,
            col=col,
        )

    fig.update_layout(
        title={
            "text": (
                f"Within-Step Blood Lactate Kinetics by Intensity Domain "
                f"(Step Marker = {step_min:.1f} min, Shaded Window = ±{time_sd_s:.0f} s)"
            ),
            "x": 0.02,
            "font": {"size": 16},
        },
        template="plotly_white",
        height=430,
        margin={"l": 60, "r": 25, "t": 88, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.12, "xanchor": "right", "x": 1.0},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12},
    )
    return fig


def plot_zone_kinetics_mpl(
    traces: dict[DomainName, ZoneStepTrace],
    step_duration_s: float = 180.0,
    time_sd_s: float = 10.0,
    show_muscle: bool = True,
    figsize: tuple[float, float] = (13.4, 4.6),
) -> Figure:
    """Publication-ready 3-panel Matplotlib figure for B1 (Zone 1, Zone 2, Zone 3 within-step kinetics)."""
    order: list[DomainName] = ["zone1", "zone2", "zone3"]
    step_min = step_duration_s / 60.0
    dt_min = time_sd_s / 60.0

    with _mpl_slide_style():
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        for idx, (ax, z) in enumerate(zip(axes, order)):
            tr = traces[z]
            color = _DOMAIN_COLORS[z]
            t_min = tr.time_s / 60.0

            if dt_min > 0:
                ax.axvspan(
                    max(0.0, step_min - dt_min),
                    min(float(t_min[-1]), step_min + dt_min),
                    color=PALETTE["gold"],
                    alpha=0.22,
                    label=f"±{time_sd_s:.0f} s Sampling Window" if idx == 0 else None,
                )
            ax.axvline(step_min, color=PALETTE["true_curve"], ls="--", lw=1.6, label=f"Step End ({step_min:.0f} min)" if idx == 0 else None)

            if tr.lac_ss_target is not None:
                ax.axhline(tr.lac_ss_target, color=PALETTE["forest"], ls=":", lw=1.6, label="True Steady State" if idx < 2 else None)
            else:
                ax.text(
                    0.05, 0.88, "No Steady State\n(Continuous Rise)", transform=ax.transAxes,
                    fontsize=9.0, fontweight="bold", color=PALETTE["crimson"],
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF2F2", "edgecolor": PALETTE["crimson"]},
                )

            if show_muscle:
                ax.plot(t_min, tr.lac_muscle, color=color, ls="--", lw=1.8, alpha=0.55, label="Muscle L_muscle(t)")
            ax.plot(t_min, tr.lac_blood, color=color, lw=2.6, label="Capillary L_blood(t)")

            l_step = float(np.interp(step_duration_s, tr.time_s, tr.lac_blood))
            ax.scatter([step_min], [l_step], color=color, edgecolor="white", s=65, zorder=5)

            ax.set_title(f"{tr.label}\n(Efflux Lag τ_lag = {tr.tau_lag_s:.0f} s)", fontsize=11.0, pad=8)
            ax.set_xlabel("Constant-Load Time (min)")
            if idx == 0:
                ax.set_ylabel("Lactate Concentration (mmol/L)")
            ax.set_ylim(bottom=0.0)
            ax.legend(loc="lower right" if idx != 0 else "upper right", fontsize=8.3)
            _despine(ax)

        fig.suptitle(
            "Domain-Separated Within-Step Lactate Kinetics & Established Muscle-to-Capillary Efflux Lag",
            fontsize=13.8,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout()
        return fig


def plot_phys_step_test_plotly(
    sim: PhysiologicalStepTestResult,
    show_muscle: bool = True,
    title: str | None = None,
) -> go.Figure:
    """B1 Bottom-Left: Full continuous L_blood(t) across step test vs. Time + synced Power staircase."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.70, 0.30],
    )
    t_min = sim.time_s / 60.0
    if title is None:
        title = (
            f"Continuous Capillary Blood Lactate Across {sim.protocol.step_duration_min:.0f}-min Step Test "
            "(Zero Device Noise)"
        )

    if show_muscle:
        fig.add_trace(
            go.Scatter(
                x=t_min,
                y=sim.lac_muscle,
                mode="lines",
                line={"color": _hex_to_rgba(PALETTE["crimson"], 0.45), "width": 1.8, "dash": "dash"},
                name="Intramuscular L_muscle(t)",
                hovertemplate="Time: %{x:.2f} min<br>Muscle: %{y:.2f} mmol/L<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=t_min,
            y=sim.lac_blood,
            mode="lines",
            line={"color": PALETTE["navy"], "width": 2.8},
            name="Continuous Capillary L_blood(t)",
            hovertemplate="Time: %{x:.2f} min<br>Blood: %{y:.2f} mmol/L<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=sim.stage_sample_time_s / 60.0,
            y=sim.stage_lac_obs,
            mode="markers",
            marker={"color": PALETTE["crimson"], "size": 9, "line": {"color": "#FFFFFF", "width": 1.4}},
            customdata=sim.stage_target_power,
            name="End-of-Step Capillary Samples",
            hovertemplate="Time: %{x:.2f} min<br>Power: %{customdata:.0f} W<br>Sampled Blood: %{y:.2f} mmol/L<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Mark domain transitions on Power staircase
    fig.add_hline(
        y=sim.phys.lt1_true_w,
        line={"color": PALETTE["forest"], "width": 1.4, "dash": "dot"},
        annotation_text=f"True LT1 ({sim.phys.lt1_true_w:.0f} W)",
        annotation_position="bottom right",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=sim.phys.mlss_true_w,
        line={"color": PALETTE["crimson"], "width": 1.4, "dash": "dot"},
        annotation_text=f"True MLSS ({sim.phys.mlss_true_w:.0f} W)",
        annotation_position="top right",
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_min,
            y=sim.power_w,
            mode="lines",
            fill="tozeroy",
            fillcolor=_hex_to_rgba(PALETTE["navy"], 0.10),
            line={"color": PALETTE["navy"], "width": 2.2},
            name="Power Staircase (W)",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title={"text": title, "x": 0.02, "font": {"size": 16}},
        template="plotly_white",
        height=520,
        margin={"l": 65, "r": 30, "t": 65, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_yaxes(title_text="Blood Lactate (mmol/L)", rangemode="tozero", gridcolor=PALETTE["light_grid"], row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(title_text="Test Time (min)", gridcolor=PALETTE["light_grid"], row=2, col=1)
    fig.update_xaxes(gridcolor=PALETTE["light_grid"], row=1, col=1)
    return fig


def plot_duration_curves_plotly(
    sims_by_dur: dict[int, PhysiologicalStepTestResult],
    title: str = "Same Athlete, Zero Noise: How Step Duration Shifts the Sampled Lactate Curve",
) -> go.Figure:
    """B1 Bottom-Right: Overlay sampled lactate vs. Power across 1-min, 3-min, and 6-min protocols."""
    fig = go.Figure()
    color_cycle = [PALETTE["crimson"], PALETTE["navy"], PALETTE["forest"], PALETTE["amber"]]
    sorted_durs = sorted(sims_by_dur.keys())
    phys = sims_by_dur[sorted_durs[0]].phys

    fig.add_vline(
        x=phys.lt1_true_w,
        line={"color": PALETTE["forest"], "width": 1.6, "dash": "dot"},
        annotation_text=f"True LT1 ({phys.lt1_true_w:.0f} W)",
        annotation_position="top left",
    )
    fig.add_vline(
        x=phys.mlss_true_w,
        line={"color": PALETTE["crimson"], "width": 1.8, "dash": "dash"},
        annotation_text=f"True MLSS ({phys.mlss_true_w:.0f} W)",
        annotation_position="top right",
    )

    for idx, dur_s in enumerate(sorted_durs):
        sim = sims_by_dur[dur_s]
        color = color_cycle[idx % len(color_cycle)]
        lbl = f"{dur_s // 60}-min steps ({dur_s} s)"
        fig.add_trace(
            go.Scatter(
                x=sim.stage_target_power,
                y=sim.stage_lac_blood_at_nom,
                mode="lines+markers",
                line={"color": color, "width": 2.6},
                marker={"color": color, "size": 8},
                name=lbl,
                hovertemplate=f"{lbl}<br>Power: %{{x:.0f}} W<br>Blood Lactate: %{{y:.2f}} mmol/L<extra></extra>",
            )
        )

    _base_plotly_layout(fig, title, "Stage Power (W)", "End-of-Step Capillary Lactate (mmol/L)", height=430)
    fig.update_yaxes(rangemode="tozero")
    return fig


def plot_step_duration_shift_plotly(
    sweep: StepDurationSweepResult,
    active_duration_s: float | None = None,
) -> go.Figure:
    """B2: Estimated LT2 (W) & LT1 (W) vs. Step Duration (1–8 min) with ±timing-offset bands."""
    fig = go.Figure()
    durs_min = sweep.durations_s / 60.0

    # True MLSS & LT1 reference lines
    fig.add_hline(
        y=sweep.phys.mlss_true_w,
        line={"color": PALETTE["crimson"], "width": 2.0, "dash": "dash"},
        annotation_text=f"True MLSS = {sweep.phys.mlss_true_w:.0f} W",
        annotation_position="top right",
    )
    fig.add_hline(
        y=sweep.phys.lt1_true_w,
        line={"color": PALETTE["forest"], "width": 1.8, "dash": "dot"},
        annotation_text=f"True LT1 = {sweep.phys.lt1_true_w:.0f} W",
        annotation_position="bottom right",
    )

    # Shaded early vs late sampling sensitivity band around LT2
    lt2_lo = np.minimum(sweep.lt2_powers_early, sweep.lt2_powers_late)
    lt2_hi = np.maximum(sweep.lt2_powers_early, sweep.lt2_powers_late)
    valid2 = np.isfinite(lt2_lo) & np.isfinite(lt2_hi)
    if np.any(valid2):
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([durs_min[valid2], durs_min[valid2][::-1]]),
                y=np.concatenate([lt2_hi[valid2], lt2_lo[valid2][::-1]]),
                fill="toself",
                fillcolor=_hex_to_rgba(PALETTE["crimson"], 0.16),
                line={"color": "rgba(0,0,0,0)"},
                name=f"LT2 Shift from ±{sweep.timing_offset_s:.0f} s Sampling Offset",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=durs_min,
            y=sweep.lt2_powers_nom,
            mode="lines+markers",
            line={"color": PALETTE["crimson"], "width": 3.0},
            marker={"color": PALETTE["crimson"], "size": 9.5},
            name="Detected LTP2 (W) — Zero Device Noise",
            hovertemplate="Step Length: %{x:.0f} min<br>Detected LTP2: %{y:.1f} W<extra></extra>",
        )
    )

    # Shaded early vs late sampling band around LT1
    lt1_lo = np.minimum(sweep.lt1_powers_early, sweep.lt1_powers_late)
    lt1_hi = np.maximum(sweep.lt1_powers_early, sweep.lt1_powers_late)
    valid1 = np.isfinite(lt1_lo) & np.isfinite(lt1_hi)
    if np.any(valid1):
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([durs_min[valid1], durs_min[valid1][::-1]]),
                y=np.concatenate([lt1_hi[valid1], lt1_lo[valid1][::-1]]),
                fill="toself",
                fillcolor=_hex_to_rgba(PALETTE["navy"], 0.15),
                line={"color": "rgba(0,0,0,0)"},
                name=f"LT1 Shift from ±{sweep.timing_offset_s:.0f} s Sampling Offset",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=durs_min,
            y=sweep.lt1_powers_nom,
            mode="lines+markers",
            line={"color": PALETTE["navy"], "width": 2.8},
            marker={"color": PALETTE["navy"], "size": 9, "symbol": "square"},
            name="Detected LT1 (W) — Zero Device Noise",
            hovertemplate="Step Length: %{x:.0f} min<br>Detected LT1: %{y:.1f} W<extra></extra>",
        )
    )

    if active_duration_s is not None:
        fig.add_vline(
            x=active_duration_s / 60.0,
            line={"color": PALETTE["gold"], "width": 2.2, "dash": "dashdot"},
            annotation_text=f"Selected: {active_duration_s / 60.0:.1f} min",
            annotation_position="top left",
        )

    _base_plotly_layout(
        fig,
        "Systematic Threshold Shift vs. Step Duration (Same Athlete, Pure Physiological Kinetics)",
        "Step Duration (min)",
        "Detected Threshold Power (W)",
        height=460,
    )
    return fig


def plot_step_duration_shift_mpl(
    sim_3min: PhysiologicalStepTestResult,
    sweep: StepDurationSweepResult,
    figsize: tuple[float, float] = (13.0, 5.2),
) -> Figure:
    """Publication-ready two-panel B2 slide figure: continuous trace + LT1/LT2 vs. Step Duration."""
    with _mpl_slide_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.05, 1.1]})

        # Panel A: 1-min vs 3-min vs 6-min lactate curves on same athlete
        for dur_s, color in [(60, PALETTE["crimson"]), (180, PALETTE["navy"]), (360, PALETTE["forest"])]:
            if dur_s in sweep.simulations:
                s = sweep.simulations[dur_s]
                ax1.plot(
                    s.stage_target_power,
                    s.stage_lac_blood_at_nom,
                    "-o",
                    color=color,
                    lw=2.3,
                    ms=5.8,
                    label=f"{dur_s // 60}-min steps ({dur_s} s)",
                )
        ax1.axvline(sweep.phys.lt1_true_w, color=PALETTE["forest"], ls=":", lw=1.6, label=f"True LT1 ({sweep.phys.lt1_true_w:.0f} W)")
        ax1.axvline(sweep.phys.mlss_true_w, color=PALETTE["crimson"], ls="--", lw=1.8, label=f"True MLSS ({sweep.phys.mlss_true_w:.0f} W)")
        ax1.set_title("A. Same Athlete Sampled at 1, 3 & 6-min Steps", pad=10)
        ax1.set_xlabel("Stage Power (W)")
        ax1.set_ylabel("End-of-Step Capillary Lactate (mmol/L)")
        ax1.set_ylim(bottom=0.0)
        ax1.legend(loc="upper left", fontsize=8.8)
        _despine(ax1)

        # Panel B: Detected LT1 & LT2 vs. Step Duration (1-8 min)
        durs_min = sweep.durations_s / 60.0
        ax2.axhline(sweep.phys.mlss_true_w, color=PALETTE["crimson"], ls="--", lw=1.8, label=f"True MLSS ({sweep.phys.mlss_true_w:.0f} W)")
        ax2.axhline(sweep.phys.lt1_true_w, color=PALETTE["forest"], ls=":", lw=1.6, label=f"True LT1 ({sweep.phys.lt1_true_w:.0f} W)")

        lt2_lo = np.minimum(sweep.lt2_powers_early, sweep.lt2_powers_late)
        lt2_hi = np.maximum(sweep.lt2_powers_early, sweep.lt2_powers_late)
        ax2.fill_between(durs_min, lt2_lo, lt2_hi, color=PALETTE["crimson"], alpha=0.16, label=f"±{sweep.timing_offset_s:.0f} s Timing Sensitivity")
        ax2.plot(durs_min, sweep.lt2_powers_nom, "-o", color=PALETTE["crimson"], lw=2.5, ms=6.5, label="Detected LTP2 (W)")

        lt1_lo = np.minimum(sweep.lt1_powers_early, sweep.lt1_powers_late)
        lt1_hi = np.maximum(sweep.lt1_powers_early, sweep.lt1_powers_late)
        ax2.fill_between(durs_min, lt1_lo, lt1_hi, color=PALETTE["navy"], alpha=0.14)
        ax2.plot(durs_min, sweep.lt1_powers_nom, "-s", color=PALETTE["navy"], lw=2.3, ms=6.0, label="Detected LT1 (W)")

        ax2.set_title("B. Systematic Protocol Bias vs. Step Duration (1–8 min)", pad=10)
        ax2.set_xlabel("Step Duration (min)")
        ax2.set_ylabel("Estimated Threshold Power (W)")
        ax2.legend(loc="upper right", fontsize=8.5)
        _despine(ax2)

        fig.suptitle(
            "Protocol-Induced Physiological Bias: Step Duration & Efflux Lag Shift Thresholds Without Noise",
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return fig


def plot_combined_test_mc_plotly(
    mc: CombinedTestMCResult,
) -> go.Figure:
    """B3: Side-by-side Plotly comparison of Part A only vs. Part A + Part B test-related Monte Carlo."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"LT1 Distribution (True LT1 = {mc.phys.lt1_true_w:.0f} W)",
            f"LT2 / MLSS Distribution (True MLSS = {mc.phys.mlss_true_w:.0f} W)",
        ),
        horizontal_spacing=0.10,
    )

    # Panel 1: LT1
    if mc.part_a.n_valid_lt1 > 0:
        fig.add_trace(
            go.Histogram(
                x=mc.part_a.lt1_samples,
                nbinsx=28,
                histnorm="probability density",
                marker_color=_hex_to_rgba(PALETTE["navy"], 0.48),
                marker_line_color=PALETTE["navy"],
                marker_line_width=1.0,
                name=f"Part A Only (Bias {mc.part_a.lt1_bias:+.1f} W, 95%w {mc.part_a.lt1_width95:.0f} W)",
            ),
            row=1,
            col=1,
        )
    if mc.part_ab.n_valid_lt1 > 0:
        fig.add_trace(
            go.Histogram(
                x=mc.part_ab.lt1_samples,
                nbinsx=28,
                histnorm="probability density",
                marker_color=_hex_to_rgba(PALETTE["crimson"], 0.45),
                marker_line_color=PALETTE["crimson"],
                marker_line_width=1.0,
                name=f"Part A + B Full Test (Bias {mc.part_ab.lt1_bias:+.1f} W, 95%w {mc.part_ab.lt1_width95:.0f} W)",
            ),
            row=1,
            col=1,
        )
    fig.add_vline(
        x=mc.phys.lt1_true_w,
        line={"color": PALETTE["true_curve"], "width": 2.4, "dash": "dash"},
        annotation_text="True LT1",
        annotation_position="top left",
        row=1,
        col=1,
    )

    # Panel 2: LT2
    if mc.part_a.n_valid_lt2 > 0:
        fig.add_trace(
            go.Histogram(
                x=mc.part_a.lt2_samples,
                nbinsx=28,
                histnorm="probability density",
                marker_color=_hex_to_rgba(PALETTE["navy"], 0.48),
                marker_line_color=PALETTE["navy"],
                marker_line_width=1.0,
                name=f"Part A Only LT2 (Bias {mc.part_a.lt2_bias:+.1f} W, 95%w {mc.part_a.lt2_width95:.0f} W)",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    if mc.part_ab.n_valid_lt2 > 0:
        fig.add_trace(
            go.Histogram(
                x=mc.part_ab.lt2_samples,
                nbinsx=28,
                histnorm="probability density",
                marker_color=_hex_to_rgba(PALETTE["crimson"], 0.45),
                marker_line_color=PALETTE["crimson"],
                marker_line_width=1.0,
                name=f"Part A + B LT2 (Bias {mc.part_ab.lt2_bias:+.1f} W, 95%w {mc.part_ab.lt2_width95:.0f} W)",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig.add_vline(
        x=mc.phys.mlss_true_w,
        line={"color": PALETTE["true_curve"], "width": 2.4, "dash": "dash"},
        annotation_text="True MLSS",
        annotation_position="top right",
        row=1,
        col=2,
    )

    fig.update_layout(
        barmode="overlay",
        title={
            "text": (
                f"Combined Test-Related Monte Carlo (N = {mc.n_sim}, {mc.protocol.step_duration_min:.0f}-min Steps): "
                "Part A Only vs. Part A + Part B"
            ),
            "x": 0.02,
            "font": {"size": 16},
        },
        template="plotly_white",
        height=470,
        margin={"l": 60, "r": 25, "t": 85, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.07, "xanchor": "right", "x": 1.0},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_xaxes(title_text="Estimated LT1 Power (W)", gridcolor=PALETTE["light_grid"], row=1, col=1)
    fig.update_xaxes(title_text="Estimated LT2 Power (W)", gridcolor=PALETTE["light_grid"], row=1, col=2)
    fig.update_yaxes(title_text="Probability Density", gridcolor=PALETTE["light_grid"], row=1, col=1)
    fig.update_yaxes(gridcolor=PALETTE["light_grid"], row=1, col=2)
    return fig


def plot_combined_test_mc_mpl(
    mc: CombinedTestMCResult,
    figsize: tuple[float, float] = (13.0, 5.2),
) -> Figure:
    """Publication-ready two-panel B3 slide figure: Part A only vs. Part A + Part B Monte Carlo."""
    with _mpl_slide_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Panel A: LT1
        if mc.part_a.n_valid_lt1 > 0:
            ax1.hist(
                mc.part_a.lt1_samples, bins=26, density=True, color=PALETTE["navy"], alpha=0.45,
                edgecolor=PALETTE["navy"], lw=0.9,
                label=f"Part A Only: Bias {mc.part_a.lt1_bias:+.1f} W | 95%w {mc.part_a.lt1_width95:.0f} W",
            )
        if mc.part_ab.n_valid_lt1 > 0:
            ax1.hist(
                mc.part_ab.lt1_samples, bins=26, density=True, color=PALETTE["crimson"], alpha=0.42,
                edgecolor=PALETTE["crimson"], lw=0.9,
                label=f"Part A + B: Bias {mc.part_ab.lt1_bias:+.1f} W | 95%w {mc.part_ab.lt1_width95:.0f} W",
            )
        ax1.axvline(mc.phys.lt1_true_w, color=PALETTE["true_curve"], ls="--", lw=2.2, label=f"True LT1 ({mc.phys.lt1_true_w:.0f} W)")
        ax1.set_title("A. LT1 Test-Related Uncertainty", pad=10)
        ax1.set_xlabel("Estimated LT1 Power (W)")
        ax1.set_ylabel("Probability Density")
        ax1.legend(loc="upper right", fontsize=8.5)
        _despine(ax1)

        # Panel B: LT2 / MLSS
        if mc.part_a.n_valid_lt2 > 0:
            ax2.hist(
                mc.part_a.lt2_samples, bins=26, density=True, color=PALETTE["navy"], alpha=0.45,
                edgecolor=PALETTE["navy"], lw=0.9,
                label=f"Part A Only: Bias {mc.part_a.lt2_bias:+.1f} W | 95%w {mc.part_a.lt2_width95:.0f} W",
            )
        if mc.part_ab.n_valid_lt2 > 0:
            ax2.hist(
                mc.part_ab.lt2_samples, bins=26, density=True, color=PALETTE["crimson"], alpha=0.42,
                edgecolor=PALETTE["crimson"], lw=0.9,
                label=f"Part A + B: Bias {mc.part_ab.lt2_bias:+.1f} W | 95%w {mc.part_ab.lt2_width95:.0f} W",
            )
        ax2.axvline(mc.phys.mlss_true_w, color=PALETTE["true_curve"], ls="--", lw=2.2, label=f"True MLSS ({mc.phys.mlss_true_w:.0f} W)")
        ax2.set_title("B. LT2 / MLSS Test-Related Uncertainty", pad=10)
        ax2.set_xlabel("Estimated LT2 Power (W)")
        ax2.legend(loc="upper right", fontsize=8.5)
        _despine(ax2)

        fig.suptitle(
            f"Combined Strictly Test-Related Uncertainty (N = {mc.n_sim}, {mc.protocol.step_duration_min:.0f}-min Steps): "
            "Pure Device/Stats (Part A) vs. + Kinetics & Efflux Lag (Part A + B)",
            fontsize=13.0,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return fig
