# Project Context: Flaws & Uncertainty in Cycling Step Testing

## Purpose
This repository builds a cohesive multi-page Python teaching app and standalone slide-figure generator for a professional-level cycling sports science presentation. It demonstrates—using transparent synthetic data and rigorous statistics—why extracting training zones or thresholds (LT1, LT2, VT1, VT2, FATmax) from physiological step tests carries unacceptably wide uncertainty.

## Active Modules & Multi-Page App Structure
Use Streamlit's modern multi-page navigation (`st.navigation` in `app.py` routing to `views/`) so the whole app feels unified, clean, and consistent:
1. **Home / Overview (`views/home.py`)** — Concise framing of the core thesis, navigation cards to all 3 modules, and a quick-reference glossary.
2. **Page 1 — Statistical Foundations (`views/foundations.py`)** — Estimators, sample mean vs. true mean, fitting a straight line to $N$ points, and what a 95% confidence interval actually means (`docs/SPEC_MODULE_0_FOUNDATIONS.md`).
3. **Page 2 — Lactate Step Tests (`views/lactate.py`)** — Existing Module 1 refactored and visually polished to match the unified app layout (`docs/SPEC_MODULE_1_LACTATE.md`).
4. **Page 3 — Spiroergometry (`views/spiro.py`)** — Pure step-test gas-exchange simulation (3 gases: $\dot{V}E$, $\dot{V}O_2$, $\dot{V}CO_2$), erratic non-periodic noise, smoothing-window lab, VT1/VT2 detection, and FATmax curve-method comparison (`docs/SPEC_MODULE_2_SPIRO.md`).

## Strict Scope Guardrails
- **Do NOT** add VO2max protocols/ramps, Critical Power / FTP models, training-zone recommendations, or slide decks yet. Keep the architecture clean so future modules can plug in easily.
- **No Jupyter notebooks required.** Generate publication-grade slide figures via clean, runnable Python scripts in `scripts/` that export `.pdf` (vector) and `.png` (300 DPI) into `figures/`.
- **Single Source of Truth (`core/`):** All simulation, noise, smoothing, regression, error propagation, and plotting logic must live in `core/`. Both `views/` and `scripts/` import exclusively from `core/`.

## Visual & UX Cohesion Rules (Apply Across All Pages)
- Consistent color palette across all modules (e.g., muted navy/slate for data, crimson for Segment 1 / VT1 / LT1, forest green for Segment 2 / VT2 / LT2, dark gold for FATmax, subtle grey for uncertainty bands, dashed black for known "true" curves/values).
- Consistent progressive tab/stage flow on every analytical page (`Stage 1 → Stage 2 → ...`) with global controls cleanly organized in the sidebar.
- Every analytical stage includes a one-click **Export Figure (PDF / PNG)** button using Matplotlib from `core/` so live configurations can be saved straight for presentation slides.
- Clean metric cards, concise coach-friendly explanations (avoid walls of jargon), and responsive Plotly charts for interactive exploration.

## Statistical & Numerical Invariants (Non-Negotiable)
1. **Full Covariance Propagation:** Never treat slope and intercept as independent uncertainties. Always propagate the full $2 \times 2$ covariance matrix $\Sigma_k$.
2. **Honest Small-Sample Intervals:** Always use Student-$t$ critical values ($n-1$ for means, $n-2$ for single lines, Welch–Satterthwaite effective dof for line intersections).
3. **Reproducibility:** Every stochastic generator and Monte Carlo routine must accept an explicit `seed: int | None` using `np.random.default_rng(seed)`.
4. **Cloud Compatibility:** Keep `requirements.txt` lean (`numpy`, `scipy<1.19`, `pandas`, `matplotlib`, `plotly`, `streamlit`) so Streamlit Community Cloud deploys cleanly without extra build failures.

## Verification
- Maintain and expand `tests/` (`pytest`) covering Foundations, Lactate, and Spiroergometry math.
- Verify `streamlit run app.py` runs cleanly across all pages with zero errors or deprecation warnings.
- Verify `python scripts/generate_all_figures.py` executes cleanly and outputs all `.pdf` and `.png` figures into `figures/`.
