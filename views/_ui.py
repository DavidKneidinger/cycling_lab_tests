"""Shared visual cohesion and figure-export components across all Streamlit pages."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.figure import Figure

from core.plotting import figure_to_bytes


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
