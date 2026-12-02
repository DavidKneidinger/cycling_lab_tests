"""Home / Overview page: core thesis, module navigation cards, and quick glossary."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from views._ui import render_page_header

render_page_header(
    module_badge="CYCLING SPORTS SCIENCE TEACHING SUITE",
    title="Flaws & Uncertainty in Cycling Step Testing",
    subtitle=(
        "Why extracting precise training zones or physiological thresholds (**LT1, LT2, VT1, VT2, FATmax**) "
        "from a single graded cycling step test carries **unacceptably wide statistical uncertainty**."
    ),
)

st.info(
    "**Core Thesis:** A cyclist's true physiological response to increasing power is **smooth**, not a set of "
    "razor-sharp corners. When we discretize that smooth curve into a handful of noisy steps—or apply rolling "
    "smoothing filters to erratic breath-by-breath gas exchange—every threshold estimator acquires tens of Watts "
    "of unavoidable uncertainty."
)

st.subheader("Explore the 3 Interactive Modules")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(
        """
        <div class="module-card" style="border-left-color: #1E3A5F;">
        <h4>Page 1 — Statistical Foundations</h4>
        <p style="font-size:0.92rem; color:#334155;">
        Build intuition before touching physiology: why a sample mean or fitted line is an
        <b>estimator</b>, what a <b>95% confidence interval</b> really means, and why fitting a
        line to only 3–5 points explodes uncertainty.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("views/foundations.py", label="Open Statistical Foundations →", icon="📐")

with c2:
    st.markdown(
        """
        <div class="module-card" style="border-left-color: #B91C1C;">
        <h4>Page 2 — Lactate Step Tests</h4>
        <p style="font-size:0.92rem; color:#334155;">
        Simulate a smooth convex lactate curve (with initial dip) and dual-axis noise. Audit
        <b>LT1 definition wars</b>, full-covariance <b>ODR/WLS piecewise LT2</b>, cut-point
        sensitivity, and Monte Carlo repeatability.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("views/lactate.py", label="Open Lactate Step Tests →", icon="🩸")

with c3:
    st.markdown(
        """
        <div class="module-card" style="border-left-color: #15803D;">
        <h4>Page 3 — Spiroergometry</h4>
        <p style="font-size:0.92rem; color:#334155;">
        Explore pure step-test 3-gas dynamics (<b>VE, VO₂, VCO₂</b>) corrupted by non-periodic
        breathing drift and mask leaks. Test the <b>Smoothing Window Lab</b>, <b>VT1/VT2</b>
        stability, and the <b>FATmax</b> curve-method illusion.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("views/spiro.py", label="Open Spiroergometry →", icon="🫁")

st.markdown("---")
st.subheader("Quick-Reference Glossary")

glossary_df = pd.DataFrame(
    [
        {
            "Term": "Estimator",
            "Plain-Language Meaning": "A number calculated from noisy test data (like a sample mean, slope, or LT2) that estimates an unknown true quantity—it changes every time you re-test.",
        },
        {
            "Term": "95% Confidence Interval (CI)",
            "Plain-Language Meaning": "A procedure that captures the true value in ~95% of repeated tests. It does NOT mean the true value sits at the center of your single test.",
        },
        {
            "Term": "Student-t & Degrees of Freedom (dof)",
            "Plain-Language Meaning": "Small samples require wider multipliers than ±1.96. Fitting a straight line to 3 points leaves dof = 1 (t = 12.71); 4 points leaves dof = 2 (t = 4.30).",
        },
        {
            "Term": "Full Covariance Propagation",
            "Plain-Language Meaning": "Slope and intercept errors are strongly correlated. Honest line-band and intersection uncertainty must propagate the full 2×2 covariance matrix.",
        },
        {
            "Term": "LT1 & LT2 (Lactate Thresholds)",
            "Plain-Language Meaning": "First sustained blood lactate rise (LT1) and piecewise inflection / steep turnpoint (LT2) estimated from discrete step-test capillary samples.",
        },
        {
            "Term": "VT1 & VT2 (Ventilatory Thresholds)",
            "Plain-Language Meaning": "First disproportionate VCO₂ rise relative to VO₂ (V-Slope, VT1) and respiratory compensation surge in VE relative to VCO₂ (VT2).",
        },
        {
            "Term": "Effective Sample Size (N_eff)",
            "Plain-Language Meaning": "Smoothing breath-by-breath data creates strong autocorrelation: 600 points smoothed with a 30 s rolling average may represent only ~30 independent observations.",
        },
        {
            "Term": "FATmax & Stoichiometry",
            "Plain-Language Meaning": "Power at peak fat oxidation (g/h) computed from the small difference 1.695·VO₂ − 1.701·VCO₂—making it hypersensitive to drift, method choice, and ±2% gas bias.",
        },
    ]
)
st.dataframe(glossary_df, width="stretch", hide_index=True)
