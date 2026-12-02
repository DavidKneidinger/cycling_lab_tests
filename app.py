"""Main entry point for the Cycling Step-Test Uncertainty Explorer multi-page Streamlit app.

Uses Streamlit's modern `st.navigation` API routing to `views/`:
    - views/home.py        : Overview, core thesis, navigation cards, and glossary
    - views/foundations.py : Module 0 — Statistical Foundations
    - views/lactate.py     : Module 1 — Lactate Step Tests
    - views/spiro.py       : Module 2 — Spiroergometry
"""

from __future__ import annotations

import streamlit as st

from views._ui import inject_shared_css

st.set_page_config(
    page_title="Cycling Step-Test Uncertainty Explorer",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_shared_css()

pages = {
    "Overview": [
        st.Page("views/home.py", title="Home & Core Thesis", icon="🏠", default=True),
    ],
    "Interactive Teaching Modules": [
        st.Page("views/foundations.py", title="1. Statistical Foundations", icon="📐"),
        st.Page("views/lactate.py", title="2. Lactate Step Tests", icon="🩸"),
        st.Page("views/spiro.py", title="3. Spiroergometry", icon="🫁"),
    ],
}

pg = st.navigation(pages)
pg.run()
