"""Interactive Plotly and publication-grade Matplotlib plotting functions for Module 1.

All visualizers consume pure data/fit dataclasses from core/ (never recomputing
statistics inside the UI or notebooks). Matplotlib figures are styled for
high-legibility presentation slides and clean vector (.pdf, .svg) + high-DPI
(.png) export.
"""

from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from core.fitting import LT2MonteCarloResult, PiecewiseFitResult
from core.generator import AthleteProfile, StepProtocol, StepTestData
from core.lt1 import LT1Estimate, LT1MonteCarloResult

PALETTE: dict[str, str] = {
    "true_curve": "#1F2937",
    "obs_points": "#1E3A5F",
    "navy": "#1E3A5F",
    "crimson": "#B91C1C",
    "forest": "#15803D",
    "gold": "#B45309",
    "uncertainty": "#94A3B8",
    "line1": "#B91C1C",
    "line2": "#15803D",
    "lt2": "#15803D",
    "amber": "#B45309",
    "emerald": "#15803D",
    "slate": "#64748B",
    "light_grid": "#E2E8F0",
    "bg": "#FFFFFF",
}

LT1_COLORS: dict[str, str] = {
    "baseline_plus_0.5": "#B45309",
    "min_plus_0.5": "#15803D",
    "fixed_2.0": "#1E3A5F",
    "first_rise_0.4": "#B91C1C",
}


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


@contextmanager
def _mpl_slide_style() -> Iterator[None]:
    """Publication / presentation-slide Matplotlib style context."""
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.5,
        "axes.titlesize": 13.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.0,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.0,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    with plt.rc_context(rc):
        yield


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(
    fig: Figure,
    output_dir: str | Path,
    stem: str,
    formats: tuple[str, ...] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> dict[str, Path]:
    """Export a Matplotlib figure cleanly to vector (.pdf, .svg) and high-DPI .png."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for fmt in formats:
        target = out_path / f"{stem}.{fmt}"
        save_kwargs: dict[str, object] = {"bbox_inches": "tight", "format": fmt}
        if fmt == "png":
            save_kwargs["dpi"] = dpi
        fig.savefig(target, **save_kwargs)
        saved[fmt] = target
    return saved


def figure_to_bytes(fig: Figure, fmt: str = "png", dpi: int = 300) -> bytes:
    """Serialize a Matplotlib figure to in-memory bytes for download buttons."""
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {"bbox_inches": "tight", "format": fmt}
    if fmt == "png":
        save_kwargs["dpi"] = dpi
    fig.savefig(buf, **save_kwargs)
    buf.seek(0)
    return buf.read()


def _base_plotly_layout(fig: go.Figure, title: str, xaxis_title: str, yaxis_title: str, height: int = 470) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0.02, "font": {"size": 17}},
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template="plotly_white",
        height=height,
        margin={"l": 65, "r": 30, "t": 60, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        hovermode="closest",
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 13},
    )
    fig.update_xaxes(showgrid=True, gridcolor=PALETTE["light_grid"], zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=PALETTE["light_grid"], zeroline=False)
    return fig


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
