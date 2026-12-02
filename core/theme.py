"""Shared color palette, Matplotlib slide styling, Plotly layout, and figure export helpers.

Single Source of Truth for visual cohesion across all analytical modules
(Foundations, Lactate, and Spiroergometry) and presentation-figure scripts.
"""

from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt
import plotly.graph_objects as go
from matplotlib.figure import Figure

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


def _base_plotly_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 470,
) -> go.Figure:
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
