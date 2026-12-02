"""Interactive Plotly and publication-grade Matplotlib visualizers for Module 2 (Spiroergometry).

Consumes pure dataclasses from `core/spiro_generator.py`, `core/spiro_smoothing.py`,
and `core/spiro_thresholds.py` using the unified slide palette from `core/plotting.py`.

Mirrors Cortex MetaMax / MetaSoft diagnostic layouts:
    - Stage 1: Clean multi-channel 3-gas physiology (with 60 s rest baseline & slow component)
    - Stage 2: Erratic non-periodic disturbances (shared vent jitter, gas noise, OU drift, leaks)
    - Stage 3: Smoothing Window Lab (lag, autocorrelation, N_eff)
    - Stage 4: MetaMax VT1 Report View (Page 13/14: V-Slope + VE/VO2 & VE/VCO2 + PetO2/PetCO2 + ExCO2)
               and MetaMax VT2 Report View (Page 15: VE vs. VCO2 + VE/VO2 & VE/VCO2 + PetO2/PetCO2),
               including grey excluded vs. red/dark-red active fit-window points and Naive vs. N_eff CI bands
    - Stage 5: MetaMax Page 17 Substrate Oxidation / FATmax Illusion & ±2% CO2 Bias
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from core.plotting import PALETTE, _base_plotly_layout, _despine, _hex_to_rgba, _mpl_slide_style
from core.spiro_generator import SpiroTestData
from core.spiro_smoothing import SmoothedSpiroData
from core.spiro_thresholds import (
    FATMAX_METHOD_LABELS,
    FatmaxMethod,
    FatmaxResult,
    PiecewiseThresholdResult,
    SpiroMonteCarloResult,
)

# Unified semantic colors for gases, end-tidal pressures, and MetaMax fit-window scatter
GAS_COLORS: dict[str, str] = {
    "vo2": PALETTE["navy"],      # Muted navy
    "vco2": PALETTE["crimson"],  # Crimson
    "ve": PALETTE["forest"],     # Forest green
    "peto2": PALETTE["navy"],    # Muted navy
    "petco2": PALETTE["crimson"],# Crimson
    "exco2": PALETTE["gold"],    # Dark gold
    "fat": PALETTE["gold"],      # Dark gold
    "cho": PALETTE["slate"],     # Slate
}

METAMAX_COLORS: dict[str, str] = {
    "excluded": "#CBD5E1",       # Muted grey excluded points
    "seg1_pts": "#DC2626",       # Red active Segment 1 points
    "seg2_pts": "#7F1D1D",       # Dark-red active Segment 2 points
    "seg1_line": PALETTE["crimson"],
    "seg2_line": PALETTE["forest"],
    "ci_naive": "#DC2626",       # Narrow naive CI highlight
    "ci_adj": "#64748B",         # Honest wider autocorrelation-adjusted CI
}

SMOOTH_OVERLAY_COLORS: list[str] = [
    PALETTE["crimson"],
    PALETTE["navy"],
    PALETTE["forest"],
    PALETTE["gold"],
]


def _leak_spans(time_s: np.ndarray, leak_mask: np.ndarray) -> list[tuple[float, float]]:
    """Extract contiguous (t_start, t_end) intervals where mask leakage occurs."""
    if not np.any(leak_mask):
        return []
    idx = np.flatnonzero(leak_mask)
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    return [(float(time_s[s]), float(time_s[e])) for s, e in zip(starts, ends)]


def _true_threshold_time_min(data: SpiroTestData, power_w: float) -> float:
    """Return the continuous reference time (min) corresponding to a true threshold power."""
    proto = data.protocol
    steps_above = (power_w - proto.start_power_w) / proto.step_increment_w
    t_s = proto.rest_baseline_s + (steps_above + 0.5) * proto.step_duration_s
    return float(np.clip(t_s / 60.0, 0.0, proto.total_duration_s / 60.0))


# ---------------------------------------------------------------------------
# Stage 1: Clean 3-Gas Physiology & Transition Sharpness
# ---------------------------------------------------------------------------


def plot_spiro_clean_plotly(data: SpiroTestData) -> go.Figure:
    """3-panel interactive view: (1) Clean 3 gases vs Time, (2) V-Slope, (3) VE vs VCO2."""
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"colspan": 2, "secondary_y": True}, None], [{}, {}]],
        subplot_titles=(
            "Clean 3-Gas Step-Test Dynamics (Rest Baseline + Organic Kinetics + Slow Component)",
            f"V-Slope (VCO2 vs. VO2) — True VT1 = {data.athlete.vt1_true_w:.0f} W",
            f"Ventilatory Slope (VE vs. VCO2) — True VT2 = {data.athlete.vt2_true_w:.0f} W",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.09,
    )
    t_min = data.time_s / 60.0

    if data.protocol.rest_baseline_s > 0.0:
        fig.add_vrect(
            x0=0.0,
            x1=data.protocol.rest_baseline_s / 60.0,
            row=1, col=1,
            fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.16),
            line_width=0,
            annotation_text="Rest (0 W)",
            annotation_position="top left",
        )

    fig.add_trace(
        go.Scatter(
            x=t_min, y=data.vo2_true, mode="lines",
            line={"color": GAS_COLORS["vo2"], "width": 2.6},
            name="VO2 (L/min)",
        ),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_min, y=data.vco2_true, mode="lines",
            line={"color": GAS_COLORS["vco2"], "width": 2.6},
            name="VCO2 (L/min)",
        ),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_min, y=data.ve_true, mode="lines",
            line={"color": GAS_COLORS["ve"], "width": 2.4, "dash": "dot"},
            name="VE (L/min, right axis)",
        ),
        row=1, col=1, secondary_y=True,
    )

    # Bottom left: V-Slope (VCO2 vs VO2) with 45-deg RER=1 line
    p_grid = np.linspace(float(data.protocol.start_power_w), float(data.protocol.step_powers[-1]), 220)
    vo2_g = np.asarray(data.athlete.vo2_ss(p_grid), dtype=float)
    vco2_g = np.asarray(data.athlete.vco2_ss(p_grid), dtype=float)
    ve_g = np.asarray(data.athlete.ve_ss(p_grid), dtype=float)

    vo2_vt1 = float(data.athlete.vo2_ss(data.athlete.vt1_true_w))
    vco2_vt1 = float(data.athlete.vco2_ss(data.athlete.vt1_true_w))
    vco2_vt2 = float(data.athlete.vco2_ss(data.athlete.vt2_true_w))
    ve_vt2 = float(data.athlete.ve_ss(data.athlete.vt2_true_w))

    ref_lo, ref_hi = float(np.min(vo2_g)), float(np.max(vo2_g))
    fig.add_trace(
        go.Scatter(
            x=[ref_lo, ref_hi], y=[ref_lo, ref_hi], mode="lines",
            line={"color": PALETTE["uncertainty"], "width": 1.6, "dash": "dash"},
            name="45° Line (RER = 1.0)",
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=vo2_g, y=vco2_g, mode="lines",
            line={"color": PALETTE["true_curve"], "width": 2.8},
            name="Clean V-Slope",
            showlegend=False,
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[vo2_vt1], y=[vco2_vt1], mode="markers",
            marker={"color": PALETTE["crimson"], "size": 11, "symbol": "diamond"},
            name=f"True VT1 ({data.athlete.vt1_true_w:.0f} W)",
        ),
        row=2, col=1,
    )

    # Bottom right: VE vs VCO2
    fig.add_trace(
        go.Scatter(
            x=vco2_g, y=ve_g, mode="lines",
            line={"color": PALETTE["true_curve"], "width": 2.8},
            name="Clean VE-VCO2",
            showlegend=False,
        ),
        row=2, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[vco2_vt2], y=[ve_vt2], mode="markers",
            marker={"color": PALETTE["forest"], "size": 11, "symbol": "diamond"},
            name=f"True VT2 ({data.athlete.vt2_true_w:.0f} W)",
        ),
        row=2, col=2,
    )

    fig.update_layout(
        template="plotly_white",
        height=690,
        margin={"l": 65, "r": 65, "t": 70, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1.0},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_xaxes(title_text="Time (min)", row=1, col=1, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="VO2 / VCO2 (L/min)", row=1, col=1, secondary_y=False, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="VE (L/min)", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="VO2 (L/min)", row=2, col=1, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="VCO2 (L/min)", row=2, col=1, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_xaxes(title_text="VCO2 (L/min)", row=2, col=2, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="VE (L/min)", row=2, col=2, showgrid=True, gridcolor=PALETTE["light_grid"])
    return fig


def plot_spiro_clean_mpl(
    data: SpiroTestData,
    figsize: tuple[float, float] = (11.5, 6.8),
) -> Figure:
    """Publication-ready Matplotlib figure for Stage 1 clean 3-gas physiology."""
    with _mpl_slide_style():
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)
        ax_top = fig.add_subplot(gs[0, :])
        ax_vs = fig.add_subplot(gs[1, 0])
        ax_ve = fig.add_subplot(gs[1, 1])

        t_min = data.time_s / 60.0
        if data.protocol.rest_baseline_s > 0.0:
            ax_top.axvspan(0.0, data.protocol.rest_baseline_s / 60.0, color=PALETTE["uncertainty"], alpha=0.18, label="Rest (0 W)")
        l1, = ax_top.plot(t_min, data.vo2_true, color=GAS_COLORS["vo2"], lw=2.3, label="VO₂ (L/min)")
        l2, = ax_top.plot(t_min, data.vco2_true, color=GAS_COLORS["vco2"], lw=2.3, label="VCO₂ (L/min)")
        ax_top.set_xlabel("Time (min)")
        ax_top.set_ylabel("VO₂ / VCO₂ (L/min)")
        ax_top_r = ax_top.twinx()
        l3, = ax_top_r.plot(t_min, data.ve_true, color=GAS_COLORS["ve"], lw=2.1, ls="--", label="VE (L/min, right)")
        ax_top_r.set_ylabel("VE (L/min)", color=GAS_COLORS["ve"])
        ax_top.legend(handles=[l1, l2, l3], loc="upper left")
        ax_top.set_title(
            f"Clean 3-Gas Step-Test Physiology (Sharpness κ = {data.athlete.sharpness:.2f}, "
            f"Baseline RER = {data.athlete.baseline_rer:.2f}, τ_O2/CO2/VE = "
            f"{data.athlete.tau_o2_eff:.0f}/{data.athlete.tau_co2_eff:.0f}/{data.athlete.tau_ve_eff:.0f} s)",
            pad=10,
        )
        _despine(ax_top)
        ax_top_r.spines["top"].set_visible(False)

        p_grid = np.linspace(float(data.protocol.start_power_w), float(data.protocol.step_powers[-1]), 220)
        vo2_g = np.asarray(data.athlete.vo2_ss(p_grid), dtype=float)
        vco2_g = np.asarray(data.athlete.vco2_ss(p_grid), dtype=float)
        ve_g = np.asarray(data.athlete.ve_ss(p_grid), dtype=float)

        ax_vs.plot([vo2_g[0], vo2_g[-1]], [vo2_g[0], vo2_g[-1]], color=PALETTE["uncertainty"], ls="--", lw=1.4, label="45° (RER = 1.0)")
        ax_vs.plot(vo2_g, vco2_g, color=PALETTE["true_curve"], lw=2.4)
        ax_vs.scatter(
            [data.athlete.vo2_ss(data.athlete.vt1_true_w)],
            [data.athlete.vco2_ss(data.athlete.vt1_true_w)],
            color=PALETTE["crimson"], s=70, marker="D", zorder=5,
            label=f"True VT1 ({data.athlete.vt1_true_w:.0f} W)",
        )
        ax_vs.set_xlabel("VO₂ (L/min)")
        ax_vs.set_ylabel("VCO₂ (L/min)")
        ax_vs.set_title("V-Slope Transition (VT1)")
        ax_vs.legend(loc="upper left", fontsize=9.2)
        _despine(ax_vs)

        ax_ve.plot(vco2_g, ve_g, color=PALETTE["true_curve"], lw=2.4)
        ax_ve.scatter(
            [data.athlete.vco2_ss(data.athlete.vt2_true_w)],
            [data.athlete.ve_ss(data.athlete.vt2_true_w)],
            color=PALETTE["forest"], s=70, marker="D", zorder=5,
            label=f"True VT2 ({data.athlete.vt2_true_w:.0f} W)",
        )
        ax_ve.set_xlabel("VCO₂ (L/min)")
        ax_ve.set_ylabel("VE (L/min)")
        ax_ve.set_title("Respiratory Compensation (VT2)")
        ax_ve.legend(loc="upper left", fontsize=9.2)
        _despine(ax_ve)

        return fig


# ---------------------------------------------------------------------------
# Stage 2: Erratic Non-Periodic Disturbances (Noise, Drift, Mask Leaks)
# ---------------------------------------------------------------------------


def plot_spiro_disturbances_plotly(
    data: SpiroTestData,
    show_true: bool = True,
    show_leaks: bool = True,
) -> go.Figure:
    """Stacked 3-row plot of corrupted breath-by-breath VE, VO2, and VCO2 vs. clean truth."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("Minute Ventilation VE (L/min)", "Oxygen Uptake VO2 (L/min)", "Carbon Dioxide Output VCO2 (L/min)"),
    )
    t_min = data.time_s / 60.0
    spans = _leak_spans(t_min, data.leak_mask) if show_leaks else []

    series = [
        (1, "VE", data.ve_obs, data.ve_true, GAS_COLORS["ve"]),
        (2, "VO2", data.vo2_obs, data.vo2_true, GAS_COLORS["vo2"]),
        (3, "VCO2", data.vco2_obs, data.vco2_true, GAS_COLORS["vco2"]),
    ]
    for row, name, obs, true_sig, col in series:
        if data.protocol.rest_baseline_s > 0.0:
            fig.add_vrect(
                x0=0.0, x1=data.protocol.rest_baseline_s / 60.0, row=row, col=1,
                fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.14),
                line_width=0,
            )
        for i, (t0, t1) in enumerate(spans):
            fig.add_vrect(
                x0=t0, x1=t1, row=row, col=1,
                fillcolor=_hex_to_rgba(PALETTE["gold"], 0.16),
                line_width=0,
                annotation_text="Mask Leak" if (row == 1 and i == 0) else None,
                annotation_position="top left",
            )
        fig.add_trace(
            go.Scatter(
                x=t_min, y=obs, mode="markers",
                marker={"color": _hex_to_rgba(col, 0.50), "size": 4.2},
                name=f"Observed {name} (Breath-by-Breath)",
            ),
            row=row, col=1,
        )
        if show_true:
            fig.add_trace(
                go.Scatter(
                    x=t_min, y=true_sig, mode="lines",
                    line={"color": PALETTE["true_curve"], "width": 2.2, "dash": "dash"},
                    name="True Clean Signal" if row == 1 else None,
                    showlegend=(row == 1),
                ),
                row=row, col=1,
            )

    fig.update_layout(
        template="plotly_white",
        height=720,
        margin={"l": 65, "r": 30, "t": 65, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1.0},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_xaxes(title_text="Time (min)", row=3, col=1)
    for r in (1, 2, 3):
        fig.update_xaxes(showgrid=True, gridcolor=PALETTE["light_grid"], row=r, col=1)
        fig.update_yaxes(showgrid=True, gridcolor=PALETTE["light_grid"], row=r, col=1)
    return fig


def plot_spiro_disturbances_mpl(
    data: SpiroTestData,
    show_true: bool = True,
    figsize: tuple[float, float] = (10.5, 7.6),
) -> Figure:
    """Publication-ready Matplotlib figure: Clean vs. erratic corrupted 3-gas signals."""
    with _mpl_slide_style():
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
        t_min = data.time_s / 60.0
        spans = _leak_spans(t_min, data.leak_mask)
        series = [
            ("VE (L/min)", data.ve_obs, data.ve_true, GAS_COLORS["ve"]),
            ("VO₂ (L/min)", data.vo2_obs, data.vo2_true, GAS_COLORS["vo2"]),
            ("VCO₂ (L/min)", data.vco2_obs, data.vco2_true, GAS_COLORS["vco2"]),
        ]
        for idx, (ax, (ylabel, obs, true_sig, col)) in enumerate(zip(axes, series)):
            if data.protocol.rest_baseline_s > 0.0:
                ax.axvspan(0.0, data.protocol.rest_baseline_s / 60.0, color=PALETTE["uncertainty"], alpha=0.14)
            for j, (t0, t1) in enumerate(spans):
                ax.axvspan(
                    t0, t1, color=PALETTE["gold"], alpha=0.18,
                    label="Sporadic Mask Leak" if (idx == 0 and j == 0) else None,
                )
            ax.scatter(t_min, obs, color=col, alpha=0.42, s=10, linewidths=0, label="Observed Breath-by-Breath")
            if show_true:
                ax.plot(t_min, true_sig, color=PALETTE["true_curve"], ls="--", lw=2.0, label="True Clean Physiology")
            ax.set_ylabel(ylabel)
            ax.legend(loc="upper left", fontsize=9.2, ncol=3)
            _despine(ax)

        axes[-1].set_xlabel("Time (min)")
        fig.suptitle(
            "Clean Physiology vs. Calibrated Non-Periodic CPET Disturbances\n"
            "(Shared Vent Jitter + Independent Gas Noise + Bounded OU Drift + Light Mask Leaks)",
            fontsize=13.0,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        return fig


# ---------------------------------------------------------------------------
# Stage 3: Dedicated Smoothing Window Lab
# ---------------------------------------------------------------------------


def _smoothing_signal_meta(data: SpiroTestData, signal_key: str) -> tuple[str, np.ndarray, np.ndarray, str]:
    key_meta = {
        "vo2": ("VO₂ (L/min)", data.vo2_obs, data.vo2_true, "vo2"),
        "vco2": ("VCO₂ (L/min)", data.vco2_obs, data.vco2_true, "vco2"),
        "ve": ("VE (L/min)", data.ve_obs, data.ve_true, "ve"),
        "peto2": ("PetO₂ (mmHg)", data.peto2_obs, data.peto2_true, "peto2"),
        "petco2": ("PetCO₂ (mmHg)", data.petco2_obs, data.petco2_true, "petco2"),
        "fat": (
            "Fat Oxidation (g/h)",
            60.0 * np.maximum(0.0, 1.695 * data.vo2_obs - 1.701 * data.vco2_obs),
            60.0 * np.maximum(0.0, 1.695 * data.vo2_true - 1.701 * data.vco2_true),
            "fat_g_h",
        ),
    }
    return key_meta[signal_key]


def plot_spiro_smoothing_lab_plotly(
    data: SpiroTestData,
    overlays: list[SmoothedSpiroData],
    signal_key: str = "vo2",
    show_raw: bool = True,
    show_true: bool = True,
) -> go.Figure:
    """Overlay multiple smoothing settings on the exact same corrupted gas signal."""
    ylabel, raw_y, true_y, attr_name = _smoothing_signal_meta(data, signal_key)
    t_min = data.time_s / 60.0

    fig = go.Figure()
    if show_raw:
        fig.add_trace(
            go.Scatter(
                x=t_min, y=raw_y, mode="markers",
                marker={"color": _hex_to_rgba(PALETTE["uncertainty"], 0.45), "size": 4.2},
                name="Raw Breath-by-Breath",
            )
        )
    if show_true:
        fig.add_trace(
            go.Scatter(
                x=t_min, y=true_y, mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.4, "dash": "dash"},
                name="True Clean Signal",
            )
        )

    for idx, sm in enumerate(overlays):
        y_sm = getattr(sm, attr_name)
        col = SMOOTH_OVERLAY_COLORS[idx % len(SMOOTH_OVERLAY_COLORS)]
        d = sm.diagnostics
        fig.add_trace(
            go.Scatter(
                x=t_min, y=y_sm, mode="lines",
                line={"color": col, "width": 2.6},
                name=f"{d.label} | lag={d.lag_s:.1f}s, N_eff={d.n_eff:.0f}/{d.n_raw}",
            )
        )

    _base_plotly_layout(
        fig,
        f"Smoothing Window Lab: {ylabel} — Phase Lag & Surviving Erratic Drift",
        "Time (min)",
        ylabel,
        height=500,
    )
    return fig


def plot_spiro_smoothing_lab_mpl(
    data: SpiroTestData,
    overlays: list[SmoothedSpiroData],
    signal_key: str = "vo2",
    figsize: tuple[float, float] = (10.8, 5.8),
) -> Figure:
    """Publication-ready Matplotlib smoothing comparison showing lag + surviving drift."""
    ylabel, raw_y, true_y, attr_name = _smoothing_signal_meta(data, signal_key)
    t_min = data.time_s / 60.0

    with _mpl_slide_style():
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(t_min, raw_y, color=PALETTE["uncertainty"], alpha=0.38, s=10, linewidths=0, label="Raw Breath-by-Breath")
        ax.plot(t_min, true_y, color=PALETTE["true_curve"], ls="--", lw=2.2, label="True Clean Signal", zorder=4)
        for idx, sm in enumerate(overlays):
            y_sm = getattr(sm, attr_name)
            col = SMOOTH_OVERLAY_COLORS[idx % len(SMOOTH_OVERLAY_COLORS)]
            d = sm.diagnostics
            ax.plot(
                t_min, y_sm, color=col, lw=2.3, zorder=5,
                label=f"{d.label} (lag {d.lag_s:.0f}s, ρ₁={d.rho1:.2f}, N_eff={d.n_eff:.0f}/{d.n_raw})",
            )
        ax.set_xlabel("Time (min)")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"Smoothing-Window Artifacts on {ylabel}: Trailing Lag, Autocorrelation & Surviving Drift",
            pad=12,
        )
        ax.legend(loc="upper left", fontsize=9.2)
        _despine(ax)
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Stage 4A: MetaMax VT1 Report View (Pages 13/14 Style)
#   V-Slope (45-deg line + fit window + Naive vs. N_eff CI)
#   + VE/VO2 & VE/VCO2 + PetO2 & PetCO2 + ExCO2
# ---------------------------------------------------------------------------


def plot_spiro_vt1_report_plotly(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    vt1: PiecewiseThresholdResult,
    show_true: bool = True,
) -> go.Figure:
    """MetaMax Page 13/14 VT1 Report View (2x2): V-Slope, VE Equivalents, PetO2/PetCO2, ExCO2."""
    vt1_hdr = (
        f"V-Slope: VT1 = {vt1.power_w:.0f} W | Naive 95% CI ±{0.5 * vt1.ci_naive_width_w:.1f} W "
        f"vs. N_eff CI ±{0.5 * vt1.ci_adj_width_w:.1f} W"
        if vt1.valid
        else f"V-Slope: Detection Failed ({vt1.status})"
    )
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{"secondary_y": True}, {}]],
        subplot_titles=(
            vt1_hdr,
            "Ventilatory Equivalents (VE/VO2 & VE/VCO2 vs. Time)",
            "End-Tidal Pressures (PetO2 & PetCO2 vs. Time)",
            "Excess CO2 (ExCO2 = VCO2 · (RER − 1) vs. Time)",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    t_min = smoothed.time_s / 60.0
    t_vt1_true = _true_threshold_time_min(data, data.athlete.vt1_true_w)
    t_vt1_det = vt1.time_s / 60.0 if (vt1.valid and np.isfinite(vt1.time_s)) else np.nan

    # --- Panel (1,1): V-Slope with 45-deg line & Grey / Red / Dark-Red points ---
    vo2_all = smoothed.vo2
    vco2_all = smoothed.vco2
    excl = ~vt1.in_window_mask

    # 45-degree identity line (RER = 1.0)
    v_lo = max(0.3, float(np.min(vo2_all)))
    v_hi = float(np.max(vo2_all))
    fig.add_trace(
        go.Scatter(
            x=[v_lo, v_hi], y=[v_lo, v_hi], mode="lines",
            line={"color": PALETTE["uncertainty"], "width": 1.6, "dash": "dash"},
            name="45° Line (RER = 1.0)",
        ),
        row=1, col=1,
    )

    # Shaded Naive vs. Autocorrelation-adjusted 95% CI bands
    if vt1.valid and np.isfinite(vt1.ci_adj_x_low) and np.isfinite(vt1.ci_adj_x_high):
        fig.add_vrect(
            x0=max(v_lo, vt1.ci_adj_x_low),
            x1=min(v_hi, vt1.ci_adj_x_high),
            row=1, col=1,
            fillcolor=_hex_to_rgba(METAMAX_COLORS["ci_adj"], 0.22),
            line={"color": METAMAX_COLORS["ci_adj"], "width": 1.0, "dash": "dot"},
            annotation_text=f"Adj CI ({vt1.ci_adj_width_w:.0f} W)",
            annotation_position="top left",
        )
    if vt1.valid and np.isfinite(vt1.ci_naive_x_low) and np.isfinite(vt1.ci_naive_x_high):
        fig.add_vrect(
            x0=max(v_lo, vt1.ci_naive_x_low),
            x1=min(v_hi, vt1.ci_naive_x_high),
            row=1, col=1,
            fillcolor=_hex_to_rgba(METAMAX_COLORS["ci_naive"], 0.28),
            line_width=0,
        )

    # Excluded grey points
    if np.any(excl):
        fig.add_trace(
            go.Scatter(
                x=vo2_all[excl], y=vco2_all[excl], mode="markers",
                marker={"color": METAMAX_COLORS["excluded"], "size": 4.5},
                name="Excluded (Outside Window)",
            ),
            row=1, col=1,
        )
    # Active Segment 1 (Red) & Segment 2 (Dark-Red)
    if np.any(vt1.seg1_mask):
        fig.add_trace(
            go.Scatter(
                x=vo2_all[vt1.seg1_mask], y=vco2_all[vt1.seg1_mask], mode="markers",
                marker={"color": METAMAX_COLORS["seg1_pts"], "size": 5.2, "opacity": 0.78},
                name=f"Active Seg 1 (S1={vt1.slope1:.2f})" if vt1.valid else "Active Seg 1",
            ),
            row=1, col=1,
        )
    if np.any(vt1.seg2_mask):
        fig.add_trace(
            go.Scatter(
                x=vo2_all[vt1.seg2_mask], y=vco2_all[vt1.seg2_mask], mode="markers",
                marker={"color": METAMAX_COLORS["seg2_pts"], "size": 5.2, "opacity": 0.82},
                name=f"Active Seg 2 (S2={vt1.slope2:.2f})" if vt1.valid else "Active Seg 2",
            ),
            row=1, col=1,
        )

    if vt1.valid:
        x1 = np.linspace(vt1.x_range[0], vt1.x_star, 40)
        x2 = np.linspace(vt1.x_star, vt1.x_range[1], 40)
        fig.add_trace(
            go.Scatter(
                x=x1, y=vt1.slope1 * x1 + vt1.intercept1, mode="lines",
                line={"color": METAMAX_COLORS["seg1_line"], "width": 3.0},
                showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x2, y=vt1.slope2 * x2 + vt1.intercept2, mode="lines",
                line={"color": METAMAX_COLORS["seg2_line"], "width": 3.0},
                showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[vt1.x_star], y=[vt1.y_star], mode="markers",
                marker={"color": PALETTE["crimson"], "size": 12, "symbol": "diamond", "line": {"color": "#FFFFFF", "width": 1.5}},
                name=f"Detected VT1 ({vt1.power_w:.0f} W)",
            ),
            row=1, col=1,
        )

    if show_true:
        fig.add_trace(
            go.Scatter(
                x=[float(data.athlete.vo2_ss(data.athlete.vt1_true_w))],
                y=[float(data.athlete.vco2_ss(data.athlete.vt1_true_w))],
                mode="markers",
                marker={"color": PALETTE["true_curve"], "size": 11, "symbol": "x"},
                name=f"True VT1 ({data.athlete.vt1_true_w:.0f} W)",
            ),
            row=1, col=1,
        )

    # --- Panel (1,2): VE/VO2 & VE/VCO2 vs. Time ---
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.ve_vo2, mode="lines",
            line={"color": PALETTE["crimson"], "width": 2.3},
            name="VE/VO2",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.ve_vco2, mode="lines",
            line={"color": PALETTE["navy"], "width": 2.3},
            name="VE/VCO2",
        ),
        row=1, col=2,
    )

    # --- Panel (2,1): PetO2 (left axis) & PetCO2 (right axis) vs. Time ---
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.peto2, mode="lines",
            line={"color": GAS_COLORS["peto2"], "width": 2.3},
            name="PetO2 (mmHg, left)",
        ),
        row=2, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.petco2, mode="lines",
            line={"color": GAS_COLORS["petco2"], "width": 2.3},
            name="PetCO2 (mmHg, right)",
        ),
        row=2, col=1, secondary_y=True,
    )

    # --- Panel (2,2): ExCO2 vs. Time ---
    fig.add_hline(y=0.0, line={"color": PALETTE["uncertainty"], "width": 1.3, "dash": "dash"}, row=2, col=2)
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.exco2, mode="lines",
            line={"color": GAS_COLORS["exco2"], "width": 2.4},
            name="ExCO2 (L/min)",
        ),
        row=2, col=2,
    )
    if show_true:
        rer_true = data.vco2_true / np.maximum(0.1, data.vo2_true)
        exco2_true = data.vco2_true * (rer_true - 1.0)
        fig.add_trace(
            go.Scatter(
                x=t_min, y=exco2_true, mode="lines",
                line={"color": PALETTE["true_curve"], "width": 1.5, "dash": "dash"},
                showlegend=False,
            ),
            row=2, col=2,
        )

    # Vertical threshold lines on all 3 time-series panels
    for r, c in ((1, 2), (2, 1), (2, 2)):
        if data.protocol.rest_baseline_s > 0.0:
            fig.add_vrect(
                x0=0.0, x1=data.protocol.rest_baseline_s / 60.0, row=r, col=c,
                fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.14),
                line_width=0,
            )
        if np.isfinite(t_vt1_det):
            fig.add_vline(
                x=t_vt1_det, row=r, col=c,
                line={"color": PALETTE["crimson"], "width": 2.0},
                annotation_text="VT1" if (r == 1 and c == 2) else None,
                annotation_position="top right",
            )
        if show_true:
            fig.add_vline(
                x=t_vt1_true, row=r, col=c,
                line={"color": PALETTE["true_curve"], "width": 1.6, "dash": "dash"},
            )

    fig.update_layout(
        template="plotly_white",
        height=740,
        margin={"l": 60, "r": 55, "t": 75, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "center", "x": 0.5, "font": {"size": 11.2}},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.0},
    )
    fig.update_xaxes(title_text="VO2 (L/min)", row=1, col=1)
    fig.update_yaxes(title_text="VCO2 (L/min)", row=1, col=1)
    fig.update_xaxes(title_text="Time (min)", row=1, col=2)
    fig.update_yaxes(title_text="Ventilatory Equivalent", row=1, col=2)
    fig.update_xaxes(title_text="Time (min)", row=2, col=1)
    fig.update_yaxes(title_text="PetO2 (mmHg)", row=2, col=1, secondary_y=False, range=[82, 128])
    fig.update_yaxes(title_text="PetCO2 (mmHg)", row=2, col=1, secondary_y=True, range=[22, 48], showgrid=False)
    fig.update_xaxes(title_text="Time (min)", row=2, col=2)
    fig.update_yaxes(title_text="ExCO2 (L/min)", row=2, col=2)

    for r in (1, 2):
        for c in (1, 2):
            fig.update_xaxes(showgrid=True, gridcolor=PALETTE["light_grid"], row=r, col=c)
            fig.update_yaxes(showgrid=True, gridcolor=PALETTE["light_grid"], row=r, col=c)
    return fig


def plot_spiro_vt1_report_mpl(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    vt1: PiecewiseThresholdResult,
    show_true: bool = True,
    figsize: tuple[float, float] = (12.4, 8.2),
) -> Figure:
    """Publication-ready Matplotlib MetaMax Page 13/14 VT1 Report View."""
    with _mpl_slide_style():
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        ax_vs, ax_eq = axes[0, 0], axes[0, 1]
        ax_pet, ax_ex = axes[1, 0], axes[1, 1]

        t_min = smoothed.time_s / 60.0
        t_vt1_true = _true_threshold_time_min(data, data.athlete.vt1_true_w)
        t_vt1_det = vt1.time_s / 60.0 if (vt1.valid and np.isfinite(vt1.time_s)) else np.nan

        # --- Panel A: V-Slope ---
        vo2_all, vco2_all = smoothed.vo2, smoothed.vco2
        excl = ~vt1.in_window_mask
        v_lo, v_hi = max(0.3, float(np.min(vo2_all))), float(np.max(vo2_all))

        if vt1.valid and np.isfinite(vt1.ci_adj_x_low) and np.isfinite(vt1.ci_adj_x_high):
            ax_vs.axvspan(
                max(v_lo, vt1.ci_adj_x_low), min(v_hi, vt1.ci_adj_x_high),
                color=METAMAX_COLORS["ci_adj"], alpha=0.22,
                label=f"Adj 95% CI ({vt1.ci_adj_width_w:.0f} W)",
            )
        if vt1.valid and np.isfinite(vt1.ci_naive_x_low) and np.isfinite(vt1.ci_naive_x_high):
            ax_vs.axvspan(
                max(v_lo, vt1.ci_naive_x_low), min(v_hi, vt1.ci_naive_x_high),
                color=METAMAX_COLORS["ci_naive"], alpha=0.30,
                label=f"Naive 95% CI ({vt1.ci_naive_width_w:.0f} W)",
            )

        ax_vs.plot([v_lo, v_hi], [v_lo, v_hi], color=PALETTE["uncertainty"], ls="--", lw=1.4, label="45° (RER = 1)")
        if np.any(excl):
            ax_vs.scatter(vo2_all[excl], vco2_all[excl], color=METAMAX_COLORS["excluded"], s=12, linewidths=0, label="Excluded")
        if np.any(vt1.seg1_mask):
            ax_vs.scatter(vo2_all[vt1.seg1_mask], vco2_all[vt1.seg1_mask], color=METAMAX_COLORS["seg1_pts"], s=14, alpha=0.72, linewidths=0, label=f"Seg 1 (S={vt1.slope1:.2f})" if vt1.valid else "Seg 1")
        if np.any(vt1.seg2_mask):
            ax_vs.scatter(vo2_all[vt1.seg2_mask], vco2_all[vt1.seg2_mask], color=METAMAX_COLORS["seg2_pts"], s=14, alpha=0.78, linewidths=0, label=f"Seg 2 (S={vt1.slope2:.2f})" if vt1.valid else "Seg 2")
        if vt1.valid:
            x1 = np.linspace(vt1.x_range[0], vt1.x_star, 40)
            x2 = np.linspace(vt1.x_star, vt1.x_range[1], 40)
            ax_vs.plot(x1, vt1.slope1 * x1 + vt1.intercept1, color=METAMAX_COLORS["seg1_line"], lw=2.4)
            ax_vs.plot(x2, vt1.slope2 * x2 + vt1.intercept2, color=METAMAX_COLORS["seg2_line"], lw=2.4)
            ax_vs.scatter([vt1.x_star], [vt1.y_star], color=PALETTE["crimson"], marker="D", s=65, edgecolor="#FFFFFF", lw=1.0, zorder=6)
        if show_true:
            ax_vs.scatter(
                [data.athlete.vo2_ss(data.athlete.vt1_true_w)],
                [data.athlete.vco2_ss(data.athlete.vt1_true_w)],
                color=PALETTE["true_curve"], marker="x", s=65, lw=2.0, zorder=7,
                label=f"True VT1 ({data.athlete.vt1_true_w:.0f} W)",
            )
        ax_vs.set_xlabel("VO₂ (L/min)")
        ax_vs.set_ylabel("VCO₂ (L/min)")
        ax_vs.set_title(
            f"A. V-Slope: VT1 = {vt1.power_w:.0f} W ({vt1.ci_inflation_ratio:.1f}× Naive CI Trap)"
            if vt1.valid else "A. V-Slope (VT1)",
            pad=8,
        )
        ax_vs.legend(loc="upper left", fontsize=8.0, ncol=2)
        _despine(ax_vs)

        # --- Panel B: VE/VO2 & VE/VCO2 ---
        ax_eq.plot(t_min, smoothed.ve_vo2, color=PALETTE["crimson"], lw=2.1, label="VE/VO₂")
        ax_eq.plot(t_min, smoothed.ve_vco2, color=PALETTE["navy"], lw=2.1, label="VE/VCO₂")
        ax_eq.set_xlabel("Time (min)")
        ax_eq.set_ylabel("Ventilatory Equivalent")
        ax_eq.set_title("B. Ventilatory Equivalents (VE/VO₂ & VE/VCO₂)", pad=8)
        ax_eq.legend(loc="upper center", fontsize=8.8, ncol=2)
        _despine(ax_eq)

        # --- Panel C: PetO2 & PetCO2 (dual axis) ---
        l_po, = ax_pet.plot(t_min, smoothed.peto2, color=GAS_COLORS["peto2"], lw=2.1, label="PetO₂ (mmHg, left)")
        ax_pet.set_xlabel("Time (min)")
        ax_pet.set_ylabel("PetO₂ (mmHg)", color=GAS_COLORS["peto2"])
        ax_pet.set_ylim(82, 128)
        ax_pet_r = ax_pet.twinx()
        l_pc, = ax_pet_r.plot(t_min, smoothed.petco2, color=GAS_COLORS["petco2"], lw=2.1, label="PetCO₂ (mmHg, right)")
        ax_pet_r.set_ylabel("PetCO₂ (mmHg)", color=GAS_COLORS["petco2"])
        ax_pet_r.set_ylim(22, 48)
        ax_pet_r.spines["top"].set_visible(False)
        ax_pet.legend(handles=[l_po, l_pc], loc="upper left", fontsize=8.5)
        ax_pet.set_title("C. End-Tidal Partial Pressures (PetO₂ & PetCO₂)", pad=8)
        _despine(ax_pet)

        # --- Panel D: ExCO2 ---
        ax_ex.axhline(0.0, color=PALETTE["uncertainty"], ls="--", lw=1.2)
        ax_ex.plot(t_min, smoothed.exco2, color=GAS_COLORS["exco2"], lw=2.2, label="Smoothed ExCO₂")
        if show_true:
            rer_true = data.vco2_true / np.maximum(0.1, data.vo2_true)
            ax_ex.plot(t_min, data.vco2_true * (rer_true - 1.0), color=PALETTE["true_curve"], ls="--", lw=1.4, label="True ExCO₂")
        ax_ex.set_xlabel("Time (min)")
        ax_ex.set_ylabel("ExCO₂ (L/min)")
        ax_ex.set_title("D. Excess CO₂ (VCO₂ · [RER − 1])", pad=8)
        ax_ex.legend(loc="upper left", fontsize=8.8)
        _despine(ax_ex)

        # Rest shading & VT1 vertical markers across time-series panels
        for ax_t in (ax_eq, ax_pet, ax_ex):
            if data.protocol.rest_baseline_s > 0.0:
                ax_t.axvspan(0.0, data.protocol.rest_baseline_s / 60.0, color=PALETTE["uncertainty"], alpha=0.14)
            if np.isfinite(t_vt1_det):
                ax_t.axvline(t_vt1_det, color=PALETTE["crimson"], lw=1.8, alpha=0.9)
            if show_true:
                ax_t.axvline(t_vt1_true, color=PALETTE["true_curve"], ls="--", lw=1.4, alpha=0.8)

        fig.suptitle(
            f"VT1 Diagnostic Report (MetaMax Style) — {smoothed.diagnostics.label} | "
            f"Detected VT1 = {vt1.power_w:.0f} W vs. True {data.athlete.vt1_true_w:.0f} W"
            if vt1.valid else f"VT1 Diagnostic Report — {smoothed.diagnostics.label}",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        return fig


# ---------------------------------------------------------------------------
# Stage 4B: MetaMax VT2 Report View (Page 15 Style)
#   Left tall panel: VE vs. VCO2 (grey excluded vs. red/dark-red active + CI bands)
#   Top-right: VE/VO2 & VE/VCO2 vs. Time
#   Bottom-right: PetO2 & PetCO2 vs. Time
# ---------------------------------------------------------------------------


def plot_spiro_vt2_report_plotly(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    vt2: PiecewiseThresholdResult,
    show_true: bool = True,
) -> go.Figure:
    """MetaMax Page 15 VT2 Report View: VE vs. VCO2 (left) + VE Equivalents & PetO2/PetCO2 (right)."""
    vt2_hdr = (
        f"VE vs. VCO2: VT2 = {vt2.power_w:.0f} W | Naive CI ±{0.5 * vt2.ci_naive_width_w:.1f} W "
        f"vs. N_eff CI ±{0.5 * vt2.ci_adj_width_w:.1f} W"
        if vt2.valid
        else f"VE vs. VCO2: Detection Failed ({vt2.status})"
    )
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"rowspan": 2}, {}], [None, {"secondary_y": True}]],
        column_widths=[0.52, 0.48],
        subplot_titles=(
            vt2_hdr,
            "Ventilatory Equivalents (VE/VO2 & VE/VCO2 vs. Time)",
            "End-Tidal Pressures (PetO2 & PetCO2 vs. Time)",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    t_min = smoothed.time_s / 60.0
    t_vt2_true = _true_threshold_time_min(data, data.athlete.vt2_true_w)
    t_vt2_det = vt2.time_s / 60.0 if (vt2.valid and np.isfinite(vt2.time_s)) else np.nan

    # --- Left tall panel: VE vs. VCO2 ---
    vc_all = smoothed.vco2
    ve_all = smoothed.ve
    excl = ~vt2.in_window_mask
    vc_lo, vc_hi = float(np.min(vc_all)), float(np.max(vc_all))

    if vt2.valid and np.isfinite(vt2.ci_adj_x_low) and np.isfinite(vt2.ci_adj_x_high):
        fig.add_vrect(
            x0=max(vc_lo, vt2.ci_adj_x_low),
            x1=min(vc_hi, vt2.ci_adj_x_high),
            row=1, col=1,
            fillcolor=_hex_to_rgba(METAMAX_COLORS["ci_adj"], 0.22),
            line={"color": METAMAX_COLORS["ci_adj"], "width": 1.0, "dash": "dot"},
            annotation_text=f"Adj CI ({vt2.ci_adj_width_w:.0f} W)",
            annotation_position="top left",
        )
    if vt2.valid and np.isfinite(vt2.ci_naive_x_low) and np.isfinite(vt2.ci_naive_x_high):
        fig.add_vrect(
            x0=max(vc_lo, vt2.ci_naive_x_low),
            x1=min(vc_hi, vt2.ci_naive_x_high),
            row=1, col=1,
            fillcolor=_hex_to_rgba(METAMAX_COLORS["ci_naive"], 0.28),
            line_width=0,
        )

    if np.any(excl):
        fig.add_trace(
            go.Scatter(
                x=vc_all[excl], y=ve_all[excl], mode="markers",
                marker={"color": METAMAX_COLORS["excluded"], "size": 4.8},
                name="Excluded (Outside Window)",
            ),
            row=1, col=1,
        )
    if np.any(vt2.seg1_mask):
        fig.add_trace(
            go.Scatter(
                x=vc_all[vt2.seg1_mask], y=ve_all[vt2.seg1_mask], mode="markers",
                marker={"color": METAMAX_COLORS["seg1_pts"], "size": 5.5, "opacity": 0.78},
                name=f"Active Seg 1 (S1={vt2.slope1:.1f} L/L)" if vt2.valid else "Active Seg 1",
            ),
            row=1, col=1,
        )
    if np.any(vt2.seg2_mask):
        fig.add_trace(
            go.Scatter(
                x=vc_all[vt2.seg2_mask], y=ve_all[vt2.seg2_mask], mode="markers",
                marker={"color": METAMAX_COLORS["seg2_pts"], "size": 5.5, "opacity": 0.84},
                name=f"Active Seg 2 (S2={vt2.slope2:.1f} L/L)" if vt2.valid else "Active Seg 2",
            ),
            row=1, col=1,
        )

    if vt2.valid:
        x1 = np.linspace(vt2.x_range[0], vt2.x_star, 40)
        x2 = np.linspace(vt2.x_star, vt2.x_range[1], 40)
        fig.add_trace(
            go.Scatter(
                x=x1, y=vt2.slope1 * x1 + vt2.intercept1, mode="lines",
                line={"color": METAMAX_COLORS["seg1_line"], "width": 3.0},
                showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x2, y=vt2.slope2 * x2 + vt2.intercept2, mode="lines",
                line={"color": METAMAX_COLORS["seg2_line"], "width": 3.0},
                showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[vt2.x_star], y=[vt2.y_star], mode="markers",
                marker={"color": PALETTE["forest"], "size": 12, "symbol": "diamond", "line": {"color": "#FFFFFF", "width": 1.5}},
                name=f"Detected VT2 ({vt2.power_w:.0f} W)",
            ),
            row=1, col=1,
        )
    if show_true:
        fig.add_trace(
            go.Scatter(
                x=[float(data.athlete.vco2_ss(data.athlete.vt2_true_w))],
                y=[float(data.athlete.ve_ss(data.athlete.vt2_true_w))],
                mode="markers",
                marker={"color": PALETTE["true_curve"], "size": 11, "symbol": "x"},
                name=f"True VT2 ({data.athlete.vt2_true_w:.0f} W)",
            ),
            row=1, col=1,
        )

    # --- Top-right: VE/VO2 & VE/VCO2 vs. Time ---
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.ve_vo2, mode="lines",
            line={"color": PALETTE["crimson"], "width": 2.3},
            name="VE/VO2",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.ve_vco2, mode="lines",
            line={"color": PALETTE["navy"], "width": 2.3},
            name="VE/VCO2",
        ),
        row=1, col=2,
    )

    # --- Bottom-right: PetO2 & PetCO2 vs. Time ---
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.peto2, mode="lines",
            line={"color": GAS_COLORS["peto2"], "width": 2.3},
            name="PetO2 (mmHg, left)",
        ),
        row=2, col=2, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_min, y=smoothed.petco2, mode="lines",
            line={"color": GAS_COLORS["petco2"], "width": 2.3},
            name="PetCO2 (mmHg, right)",
        ),
        row=2, col=2, secondary_y=True,
    )

    for r in (1, 2):
        if data.protocol.rest_baseline_s > 0.0:
            fig.add_vrect(
                x0=0.0, x1=data.protocol.rest_baseline_s / 60.0, row=r, col=2,
                fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.14),
                line_width=0,
            )
        if np.isfinite(t_vt2_det):
            fig.add_vline(
                x=t_vt2_det, row=r, col=2,
                line={"color": PALETTE["forest"], "width": 2.0},
                annotation_text="VT2" if r == 1 else None,
                annotation_position="top left",
            )
        if show_true:
            fig.add_vline(
                x=t_vt2_true, row=r, col=2,
                line={"color": PALETTE["true_curve"], "width": 1.6, "dash": "dash"},
            )

    fig.update_layout(
        template="plotly_white",
        height=700,
        margin={"l": 60, "r": 55, "t": 75, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "center", "x": 0.5, "font": {"size": 11.2}},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.0},
    )
    fig.update_xaxes(title_text="VCO2 (L/min)", row=1, col=1, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="VE (L/min)", row=1, col=1, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_xaxes(title_text="Time (min)", row=1, col=2, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="Ventilatory Equivalent", row=1, col=2, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_xaxes(title_text="Time (min)", row=2, col=2, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="PetO2 (mmHg)", row=2, col=2, secondary_y=False, range=[82, 128], showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="PetCO2 (mmHg)", row=2, col=2, secondary_y=True, range=[22, 48], showgrid=False)
    return fig


def plot_spiro_vt2_report_mpl(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    vt2: PiecewiseThresholdResult,
    show_true: bool = True,
    figsize: tuple[float, float] = (12.4, 7.2),
) -> Figure:
    """Publication-ready Matplotlib MetaMax Page 15 VT2 Report View (3-panel layout)."""
    with _mpl_slide_style():
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.34, wspace=0.28)
        ax_ve = fig.add_subplot(gs[:, 0])
        ax_eq = fig.add_subplot(gs[0, 1])
        ax_pet = fig.add_subplot(gs[1, 1])

        t_min = smoothed.time_s / 60.0
        t_vt2_true = _true_threshold_time_min(data, data.athlete.vt2_true_w)
        t_vt2_det = vt2.time_s / 60.0 if (vt2.valid and np.isfinite(vt2.time_s)) else np.nan

        # --- Left panel: VE vs. VCO2 ---
        vc_all, ve_all = smoothed.vco2, smoothed.ve
        excl = ~vt2.in_window_mask
        vc_lo, vc_hi = float(np.min(vc_all)), float(np.max(vc_all))

        if vt2.valid and np.isfinite(vt2.ci_adj_x_low) and np.isfinite(vt2.ci_adj_x_high):
            ax_ve.axvspan(
                max(vc_lo, vt2.ci_adj_x_low), min(vc_hi, vt2.ci_adj_x_high),
                color=METAMAX_COLORS["ci_adj"], alpha=0.22,
                label=f"Adj 95% CI ({vt2.ci_adj_width_w:.0f} W)",
            )
        if vt2.valid and np.isfinite(vt2.ci_naive_x_low) and np.isfinite(vt2.ci_naive_x_high):
            ax_ve.axvspan(
                max(vc_lo, vt2.ci_naive_x_low), min(vc_hi, vt2.ci_naive_x_high),
                color=METAMAX_COLORS["ci_naive"], alpha=0.30,
                label=f"Naive 95% CI ({vt2.ci_naive_width_w:.0f} W)",
            )
        if np.any(excl):
            ax_ve.scatter(vc_all[excl], ve_all[excl], color=METAMAX_COLORS["excluded"], s=14, linewidths=0, label="Excluded")
        if np.any(vt2.seg1_mask):
            ax_ve.scatter(vc_all[vt2.seg1_mask], ve_all[vt2.seg1_mask], color=METAMAX_COLORS["seg1_pts"], s=16, alpha=0.72, linewidths=0, label=f"Seg 1 (S={vt2.slope1:.1f} L/L)" if vt2.valid else "Seg 1")
        if np.any(vt2.seg2_mask):
            ax_ve.scatter(vc_all[vt2.seg2_mask], ve_all[vt2.seg2_mask], color=METAMAX_COLORS["seg2_pts"], s=16, alpha=0.80, linewidths=0, label=f"Seg 2 (S={vt2.slope2:.1f} L/L)" if vt2.valid else "Seg 2")
        if vt2.valid:
            x1 = np.linspace(vt2.x_range[0], vt2.x_star, 40)
            x2 = np.linspace(vt2.x_star, vt2.x_range[1], 40)
            ax_ve.plot(x1, vt2.slope1 * x1 + vt2.intercept1, color=METAMAX_COLORS["seg1_line"], lw=2.6)
            ax_ve.plot(x2, vt2.slope2 * x2 + vt2.intercept2, color=METAMAX_COLORS["seg2_line"], lw=2.6)
            ax_ve.scatter([vt2.x_star], [vt2.y_star], color=PALETTE["forest"], marker="D", s=70, edgecolor="#FFFFFF", lw=1.1, zorder=6)
        if show_true:
            ax_ve.scatter(
                [data.athlete.vco2_ss(data.athlete.vt2_true_w)],
                [data.athlete.ve_ss(data.athlete.vt2_true_w)],
                color=PALETTE["true_curve"], marker="x", s=70, lw=2.0, zorder=7,
                label=f"True VT2 ({data.athlete.vt2_true_w:.0f} W)",
            )
        ax_ve.set_xlabel("VCO₂ (L/min)")
        ax_ve.set_ylabel("VE (L/min)")
        ax_ve.set_title(
            f"A. VE vs. VCO₂: VT2 = {vt2.power_w:.0f} W ({vt2.ci_inflation_ratio:.1f}× Naive CI Trap)"
            if vt2.valid else "A. VE vs. VCO₂ (VT2)",
            pad=8,
        )
        ax_ve.legend(loc="upper left", fontsize=8.5)
        _despine(ax_ve)

        # --- Top-right: VE/VO2 & VE/VCO2 ---
        ax_eq.plot(t_min, smoothed.ve_vo2, color=PALETTE["crimson"], lw=2.1, label="VE/VO₂")
        ax_eq.plot(t_min, smoothed.ve_vco2, color=PALETTE["navy"], lw=2.1, label="VE/VCO₂")
        ax_eq.set_xlabel("Time (min)")
        ax_eq.set_ylabel("Ventilatory Equivalent")
        ax_eq.set_title("B. Ventilatory Equivalents (VE/VO₂ & VE/VCO₂)", pad=8)
        ax_eq.legend(loc="upper center", fontsize=8.8, ncol=2)
        _despine(ax_eq)

        # --- Bottom-right: PetO2 & PetCO2 ---
        l_po, = ax_pet.plot(t_min, smoothed.peto2, color=GAS_COLORS["peto2"], lw=2.1, label="PetO₂ (mmHg, left)")
        ax_pet.set_xlabel("Time (min)")
        ax_pet.set_ylabel("PetO₂ (mmHg)", color=GAS_COLORS["peto2"])
        ax_pet.set_ylim(82, 128)
        ax_pet_r = ax_pet.twinx()
        l_pc, = ax_pet_r.plot(t_min, smoothed.petco2, color=GAS_COLORS["petco2"], lw=2.1, label="PetCO₂ (mmHg, right)")
        ax_pet_r.set_ylabel("PetCO₂ (mmHg)", color=GAS_COLORS["petco2"])
        ax_pet_r.set_ylim(22, 48)
        ax_pet_r.spines["top"].set_visible(False)
        ax_pet.legend(handles=[l_po, l_pc], loc="upper left", fontsize=8.5)
        ax_pet.set_title("C. End-Tidal Pressures (PetO₂ & PetCO₂)", pad=8)
        _despine(ax_pet)

        for ax_t in (ax_eq, ax_pet):
            if data.protocol.rest_baseline_s > 0.0:
                ax_t.axvspan(0.0, data.protocol.rest_baseline_s / 60.0, color=PALETTE["uncertainty"], alpha=0.14)
            if np.isfinite(t_vt2_det):
                ax_t.axvline(t_vt2_det, color=PALETTE["forest"], lw=1.8, alpha=0.9)
            if show_true:
                ax_t.axvline(t_vt2_true, color=PALETTE["true_curve"], ls="--", lw=1.4, alpha=0.8)

        fig.suptitle(
            f"VT2 Diagnostic Report (MetaMax Page 15 Style) — {smoothed.diagnostics.label} | "
            f"Detected VT2 = {vt2.power_w:.0f} W vs. True {data.athlete.vt2_true_w:.0f} W"
            if vt2.valid else f"VT2 Diagnostic Report — {smoothed.diagnostics.label}",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        fig.subplots_adjust(top=0.89, bottom=0.09, left=0.07, right=0.93)
        return fig


def plot_spiro_vt_detection_plotly(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    vt1: PiecewiseThresholdResult,
    vt2: PiecewiseThresholdResult,
) -> go.Figure:
    """Backwards-compatible combined VT1/VT2 overview (delegates to MetaMax VT1 report view)."""
    return plot_spiro_vt1_report_plotly(data, smoothed, vt1, show_true=True)


# ---------------------------------------------------------------------------
# Stage 4C: VT1 & VT2 Monte Carlo Repeatability
# ---------------------------------------------------------------------------


def plot_spiro_vt_mc_plotly(mc: SpiroMonteCarloResult) -> go.Figure:
    """Side-by-side Monte Carlo histograms for detected VT1 and VT2 vs. true thresholds."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"VT1 Repeatability (95% Spread: {mc.vt1.width_95_w:.0f} W)",
            f"VT2 Repeatability (95% Spread: {mc.vt2.width_95_w:.0f} W)",
        ),
        horizontal_spacing=0.10,
    )
    for col_idx, (st_m, color) in enumerate([(mc.vt1, PALETTE["crimson"]), (mc.vt2, PALETTE["forest"])], start=1):
        if st_m.n_valid > 0:
            fig.add_trace(
                go.Histogram(
                    x=st_m.samples_w,
                    nbinsx=26,
                    marker={"color": _hex_to_rgba(color, 0.72), "line": {"color": "#FFFFFF", "width": 0.8}},
                    name=f"{st_m.label} (n={st_m.n_valid})",
                ),
                row=1, col=col_idx,
            )
            fig.add_vrect(
                x0=st_m.ci_95_low, x1=st_m.ci_95_high,
                fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.22),
                line_width=0,
                row=1, col=col_idx,
            )
        fig.add_vline(
            x=st_m.true_w,
            line={"color": PALETTE["true_curve"], "width": 2.5, "dash": "dash"},
            annotation_text=f"True = {st_m.true_w:.0f} W",
            annotation_position="top",
            row=1, col=col_idx,
        )

    fig.update_layout(
        template="plotly_white",
        height=400,
        margin={"l": 60, "r": 30, "t": 65, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "xanchor": "right", "x": 1.0},
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.5},
    )
    fig.update_xaxes(title_text="Detected VT1 Power (W)", row=1, col=1, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_xaxes(title_text="Detected VT2 Power (W)", row=1, col=2, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(title_text="Simulated Tests", row=1, col=1, showgrid=True, gridcolor=PALETTE["light_grid"])
    fig.update_yaxes(showgrid=True, gridcolor=PALETTE["light_grid"], row=1, col=2)
    return fig


def plot_spiro_vt_mc_mpl(
    mc: SpiroMonteCarloResult,
    figsize: tuple[float, float] = (11.5, 4.8),
) -> Figure:
    """Publication-ready Matplotlib VT1 & VT2 Monte Carlo repeatability figure."""
    with _mpl_slide_style():
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        for ax, st_m, color in [
            (axes[0], mc.vt1, PALETTE["crimson"]),
            (axes[1], mc.vt2, PALETTE["forest"]),
        ]:
            if st_m.n_valid > 0:
                ax.axvspan(st_m.ci_95_low, st_m.ci_95_high, color=PALETTE["uncertainty"], alpha=0.28, label=f"95% Range ({st_m.width_95_w:.0f} W)")
                ax.hist(st_m.samples_w, bins=24, color=color, alpha=0.75, edgecolor="#FFFFFF", linewidth=0.8)
            ax.axvline(st_m.true_w, color=PALETTE["true_curve"], ls="--", lw=2.3, label=f"True = {st_m.true_w:.0f} W")
            ax.set_xlabel("Detected Threshold Power (W)")
            ax.set_ylabel("Simulated Tests")
            ax.set_title(
                f"{st_m.label}\nBias = {st_m.bias_w:+.1f} W | SD = {st_m.sd_w:.1f} W | 95% Width = {st_m.width_95_w:.0f} W",
                pad=10,
            )
            ax.legend(loc="upper right", fontsize=9.2)
            _despine(ax)

        fig.suptitle(
            f"VT1 & VT2 Repeatability Across {mc.n_sim} Independent Noisy Tests ({mc.smoothing_method}, {mc.window_s:.0f} s)",
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Stage 5: FATmax Curve-Method Comparison & Bias Sensitivity (MetaMax Page 17)
# ---------------------------------------------------------------------------


def plot_spiro_fatmax_plotly(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    fatmax: FatmaxResult,
    active_methods: tuple[str, ...] = ("smoothed_peak", "step_end_avg", "poly_fit", "fatmax_zone"),
    show_true: bool = True,
    show_cho: bool = True,
) -> go.Figure:
    """Interactive Fat & CHO oxidation plot (MetaMax Page 17 style) with selectable FATmax methods."""
    fig = make_subplots(specs=[[{"secondary_y": show_cho}]])
    active = smoothed.step_idx >= 0
    p_cont = smoothed.power_cont_w[active]

    if "fatmax_zone" in active_methods and np.isfinite(fatmax.zone_low_w) and np.isfinite(fatmax.zone_high_w):
        fig.add_vrect(
            x0=fatmax.zone_low_w,
            x1=fatmax.zone_high_w,
            fillcolor=_hex_to_rgba(PALETTE["gold"], 0.16),
            line_width=0,
            annotation_text=f"≥90% Fatmax Zone ({fatmax.zone_width_w:.0f} W wide)",
            annotation_position="top",
        )

    fig.add_trace(
        go.Scatter(
            x=p_cont, y=smoothed.fat_g_h[active], mode="lines",
            line={"color": _hex_to_rgba(PALETTE["gold"], 0.72), "width": 2.0},
            name="Smoothed Fat(t) (g/h)",
        ),
        secondary_y=False,
    )

    if show_true:
        p_grid = np.linspace(float(data.protocol.start_power_w), float(data.protocol.step_powers[-1]), 220)
        fat_true = np.asarray(data.athlete.fat_ss(p_grid), dtype=float)
        fig.add_trace(
            go.Scatter(
                x=p_grid, y=fat_true, mode="lines",
                line={"color": PALETTE["true_curve"], "width": 2.6, "dash": "dash"},
                name=f"True Fat Curve (FATmax = {data.fatmax_true_w:.0f} W)",
            ),
            secondary_y=False,
        )

    if "smoothed_peak" in active_methods and fatmax.valid_smoothed:
        fig.add_trace(
            go.Scatter(
                x=[fatmax.smoothed_peak_w], y=[fatmax.smoothed_peak_g_h], mode="markers",
                marker={"color": PALETTE["crimson"], "size": 12, "symbol": "triangle-up", "line": {"color": "#FFFFFF", "width": 1.3}},
                name=f"Smoothed Peak ({fatmax.smoothed_peak_w:.0f} W)",
            ),
            secondary_y=False,
        )

    if "step_end_avg" in active_methods:
        fig.add_trace(
            go.Scatter(
                x=fatmax.step_powers, y=fatmax.step_fat_g_h, mode="markers+lines",
                marker={"color": PALETTE["navy"], "size": 9, "symbol": "square"},
                line={"color": PALETTE["navy"], "width": 1.8, "dash": "dot"},
                name=f"Step-End Avg (Peak {fatmax.step_end_peak_w:.0f} W)" if fatmax.valid_step_end else "Step-End Avg",
            ),
            secondary_y=False,
        )

    if "poly_fit" in active_methods and fatmax.valid_poly:
        fig.add_trace(
            go.Scatter(
                x=fatmax.poly_grid_w, y=fatmax.poly_grid_fat, mode="lines",
                line={"color": PALETTE["forest"], "width": 3.0},
                name=f"Poly-{fatmax.poly_order} Fit (Peak {fatmax.poly_peak_w:.0f} W)",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=[fatmax.poly_peak_w], y=[fatmax.poly_peak_g_h], mode="markers",
                marker={"color": PALETTE["forest"], "size": 12, "symbol": "diamond", "line": {"color": "#FFFFFF", "width": 1.4}},
                showlegend=False,
            ),
            secondary_y=False,
        )

    if show_cho:
        fig.add_trace(
            go.Scatter(
                x=p_cont, y=smoothed.cho_g_h[active], mode="lines",
                line={"color": _hex_to_rgba(PALETTE["slate"], 0.55), "width": 1.8, "dash": "dot"},
                name="CHO Oxidation (g/h, right axis)",
            ),
            secondary_y=True,
        )

    _base_plotly_layout(
        fig,
        f"The FATmax Illusion (MetaMax Page 17 Style) — CO2 Bias: {data.noise.co2_bias_pct:+.1f}%",
        "Power (W)",
        "Fat Oxidation (g/h)",
        height=500,
    )
    fig.update_yaxes(rangemode="tozero", secondary_y=False)
    if show_cho:
        fig.update_yaxes(title_text="CHO Oxidation (g/h)", rangemode="tozero", showgrid=False, secondary_y=True)
    return fig


def plot_spiro_fatmax_mc_plotly(mc: SpiroMonteCarloResult) -> go.Figure:
    """3-panel Monte Carlo histograms comparing FATmax spread across all 3 curve methods."""
    methods: tuple[FatmaxMethod, ...] = ("smoothed_peak", "step_end_avg", "poly_fit")
    colors = [PALETTE["crimson"], PALETTE["navy"], PALETTE["forest"]]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[
            f"{FATMAX_METHOD_LABELS[m]}<br>95% Spread: {mc.fatmax[m].width_95_w:.0f} W"
            for m in methods
        ],
        horizontal_spacing=0.07,
    )
    for col_idx, (m, col) in enumerate(zip(methods, colors), start=1):
        st_m = mc.fatmax[m]
        if st_m.n_valid > 0:
            fig.add_trace(
                go.Histogram(
                    x=st_m.samples_w,
                    nbinsx=22,
                    marker={"color": _hex_to_rgba(col, 0.72), "line": {"color": "#FFFFFF", "width": 0.8}},
                    name=st_m.label,
                ),
                row=1, col=col_idx,
            )
            fig.add_vrect(
                x0=st_m.ci_95_low, x1=st_m.ci_95_high,
                fillcolor=_hex_to_rgba(PALETTE["uncertainty"], 0.22),
                line_width=0,
                row=1, col=col_idx,
            )
        fig.add_vline(
            x=st_m.true_w,
            line={"color": PALETTE["true_curve"], "width": 2.4, "dash": "dash"},
            annotation_text=f"True {st_m.true_w:.0f} W" if col_idx == 1 else None,
            row=1, col=col_idx,
        )

    fig.update_layout(
        template="plotly_white",
        height=390,
        margin={"l": 55, "r": 25, "t": 75, "b": 55},
        showlegend=False,
        font={"family": "Inter, DejaVu Sans, Arial, sans-serif", "size": 12.0},
    )
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="Detected FATmax (W)", row=1, col=c, showgrid=True, gridcolor=PALETTE["light_grid"])
        fig.update_yaxes(showgrid=True, gridcolor=PALETTE["light_grid"], row=1, col=c)
    fig.update_yaxes(title_text="Simulated Tests", row=1, col=1)
    return fig


def plot_spiro_fatmax_mpl(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    fatmax: FatmaxResult,
    mc: SpiroMonteCarloResult | None = None,
    figsize: tuple[float, float] = (12.0, 5.4),
) -> Figure:
    """Publication-ready Matplotlib FATmax figure (single test methods + optional MC spread)."""
    with _mpl_slide_style():
        if mc is not None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.25, 1.0]})
        else:
            fig, ax1 = plt.subplots(figsize=(8.8, 5.2))
            ax2 = None

        active = smoothed.step_idx >= 0
        p_cont = smoothed.power_cont_w[active]
        p_grid = np.linspace(float(data.protocol.start_power_w), float(data.protocol.step_powers[-1]), 220)

        if np.isfinite(fatmax.zone_low_w) and np.isfinite(fatmax.zone_high_w):
            ax1.axvspan(
                fatmax.zone_low_w, fatmax.zone_high_w, color=PALETTE["gold"], alpha=0.16,
                label=f"≥90% Zone ({fatmax.zone_width_w:.0f} W wide)",
            )
        ax1.plot(p_cont, smoothed.fat_g_h[active], color=PALETTE["gold"], lw=1.6, alpha=0.75, label="Smoothed Fat(t)")
        ax1.plot(
            p_grid, data.athlete.fat_ss(p_grid), color=PALETTE["true_curve"], ls="--", lw=2.2,
            label=f"True Fat Curve ({data.fatmax_true_w:.0f} W)",
        )
        ax1.plot(
            fatmax.step_powers, fatmax.step_fat_g_h, "s:", color=PALETTE["navy"], ms=6, lw=1.4,
            label=f"Step-End Avg ({fatmax.step_end_peak_w:.0f} W)" if fatmax.valid_step_end else "Step-End Avg",
        )
        if fatmax.valid_poly:
            ax1.plot(
                fatmax.poly_grid_w, fatmax.poly_grid_fat, color=PALETTE["forest"], lw=2.6,
                label=f"Poly-{fatmax.poly_order} ({fatmax.poly_peak_w:.0f} W)",
            )
        if fatmax.valid_smoothed:
            ax1.scatter(
                [fatmax.smoothed_peak_w], [fatmax.smoothed_peak_g_h],
                color=PALETTE["crimson"], marker="^", s=90, zorder=6,
                label=f"Smoothed Peak ({fatmax.smoothed_peak_w:.0f} W)",
            )
        ax1.set_xlabel("Power (W)")
        ax1.set_ylabel("Fat Oxidation (g/h)")
        ax1.set_ylim(bottom=0)
        ax1.set_title("A. FATmax Curve-Method Comparison (Single Test)", pad=10)
        ax1.legend(loc="upper right", fontsize=8.8)
        _despine(ax1)

        if ax2 is not None and mc is not None:
            methods: tuple[FatmaxMethod, ...] = ("smoothed_peak", "step_end_avg", "poly_fit")
            colors = [PALETTE["crimson"], PALETTE["navy"], PALETTE["forest"]]
            y_pos = np.arange(len(methods))
            max_x = data.fatmax_true_w
            for idx, (m, col) in enumerate(zip(methods, colors)):
                st_m = mc.fatmax[m]
                if st_m.n_valid > 0:
                    ax2.plot([st_m.ci_95_low, st_m.ci_95_high], [idx, idx], color=col, lw=4.5, alpha=0.8)
                    ax2.scatter([st_m.median_w], [idx], color=col, s=75, zorder=5)
                    ax2.text(
                        st_m.ci_95_high + 5.0, idx, f"95% width:\n{st_m.width_95_w:.0f} W",
                        va="center", fontsize=9.0, color=col, fontweight="bold",
                    )
                    max_x = max(max_x, st_m.ci_95_high)
            ax2.axvline(data.fatmax_true_w, color=PALETTE["true_curve"], ls="--", lw=2.2, label=f"True FATmax = {data.fatmax_true_w:.0f} W")
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([FATMAX_METHOD_LABELS[m] for m in methods])
            ax2.set_ylim(-0.55, len(methods) - 0.30)
            ax2.set_xlim(right=max_x + 48.0)
            ax2.set_xlabel("Detected FATmax Power (W)")
            ax2.set_title(f"B. Monte Carlo 95% Spread (n = {mc.n_sim})", pad=10)
            ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=9.2)
            _despine(ax2)

        fig.tight_layout()
        return fig


def plot_spiro_fatmax_bias_mpl(
    data_neg: SpiroTestData,
    data_zero: SpiroTestData,
    data_pos: SpiroTestData,
    sm_neg: SmoothedSpiroData,
    sm_zero: SmoothedSpiroData,
    sm_pos: SmoothedSpiroData,
    fm_neg: FatmaxResult,
    fm_zero: FatmaxResult,
    fm_pos: FatmaxResult,
    figsize: tuple[float, float] = (9.6, 5.4),
) -> Figure:
    """Publication-ready slide figure showing how ±2% CO2 analyzer calibration bias destroys FATmax."""
    with _mpl_slide_style():
        fig, ax = plt.subplots(figsize=figsize)
        p_grid = np.linspace(float(data_zero.protocol.start_power_w), float(data_zero.protocol.step_powers[-1]), 220)
        ax.plot(
            p_grid, data_zero.athlete.fat_ss(p_grid), color=PALETTE["true_curve"], ls="--", lw=2.3,
            label=f"True Underlying Fat Curve (FATmax = {data_zero.fatmax_true_w:.0f} W)",
        )
        entries = [
            ("-2% CO₂ Bias", fm_neg, PALETTE["navy"]),
            ("0% Calibration Bias", fm_zero, PALETTE["forest"]),
            ("+2% CO₂ Bias", fm_pos, PALETTE["crimson"]),
        ]
        for lbl, fm, col in entries:
            if fm.valid_poly:
                ax.plot(
                    fm.poly_grid_w, fm.poly_grid_fat, color=col, lw=2.6,
                    label=f"{lbl}: Poly FATmax = {fm.poly_peak_w:.0f} W (Peak {fm.poly_peak_g_h:.1f} g/h)",
                )
                ax.scatter([fm.poly_peak_w], [fm.poly_peak_g_h], color=col, s=75, marker="D", zorder=5)

        ax.set_xlabel("Power (W)")
        ax.set_ylabel("Estimated Fat Oxidation (g/h)")
        ax.set_ylim(bottom=0)
        ax.set_title(
            "Stoichiometric Fragility: Impact of ±2% CO₂ Sensor Calibration Bias on FATmax\n"
            "(Identical Athlete, Identical Test — Tiny Gas-Analyzer Offset)",
            pad=12,
        )
        ax.legend(loc="upper right", fontsize=9.5)
        _despine(ax)
        fig.tight_layout()
        return fig
