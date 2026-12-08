"""Shared visual cohesion and figure-export components across all Streamlit pages."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.figure import Figure

from core.theme import figure_to_bytes


def inject_shared_css() -> None:
    """Apply clean, understated typography and card styling across all pages."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 0.55rem;
            padding: 0.7rem 0.9rem;
        }
        .module-card {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #1E3A5F;
            border-radius: 0.5rem;
            padding: 1.0rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .gas-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 0.5rem;
            padding: 0.85rem 1.0rem;
            height: 100%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(module_badge: str, title: str, subtitle: str) -> None:
    """Consistent header banner for every analytical page."""
    st.caption(module_badge)
    st.title(title)
    st.markdown(subtitle)


def render_export_buttons(
    fig_builder: Callable[[], Figure],
    stem: str,
    key_prefix: str,
) -> None:
    """One-click Export Figure (PDF / PNG) control using core/ Matplotlib figures."""
    with st.expander("Export Figure (PDF / PNG — Slide Ready)", expanded=False):
        st.caption(
            "Generates a publication-grade Matplotlib figure directly from the current live configuration."
        )
        c1, c2 = st.columns(2)
        fig = fig_builder()
        try:
            c1.download_button(
                "Export PDF (Vector)",
                data=figure_to_bytes(fig, fmt="pdf"),
                file_name=f"{stem}.pdf",
                mime="application/pdf",
                key=f"{key_prefix}_pdf",
                width="stretch",
            )
            c2.download_button(
                "Export PNG (300 DPI)",
                data=figure_to_bytes(fig, fmt="png", dpi=300),
                file_name=f"{stem}.png",
                mime="image/png",
                key=f"{key_prefix}_png",
                width="stretch",
            )
        finally:
            plt.close(fig)


def render_references_expander(
    explanation_md: str,
    citations: list[str],
    title: str = "Extended Explanation & Literature References",
) -> None:
    """Consistent expandable explanation + verified primary literature footer."""
    with st.expander(title, expanded=False):
        st.markdown(explanation_md)
        st.markdown("**Verified Literature References:**")
        for cite in citations:
            st.markdown(f"- {cite}")


def render_methodological_disclaimer() -> None:
    """Prominent neutrality disclaimer on piecewise linear fitting vs. alternative threshold methods."""
    st.warning(
        "**Methodological Note:** Piecewise two-line regression (LTP2; Hofmann et al., 1997; Binder et al., 2008) "
        "is used here purely to illustrate how measurement noise, small sample sizes, and protocol design propagate "
        "into threshold estimates. This does **not** mean coaches should switch to alternative mathematical definitions "
        "such as **Dmax** (Cheng et al., 1992), **modified Dmax** (Bishop et al., 1998), fixed 4 mmol/L, or log-log "
        "models—all curve-based threshold methods inherit the same underlying measurement noise, curve-shape sensitivity, "
        "and stage-duration bias (Faude et al., 2009; Jamnick et al., 2018)."
    )
