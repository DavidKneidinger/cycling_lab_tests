# Project Context: Flaws & Uncertainty in Cycling Step Testing

## Purpose
This repository builds a cohesive multi-page Python teaching app and standalone slide-figure generator for a professional-level cycling sports science presentation. It demonstrates—using transparent synthetic data and rigorous statistics—why extracting training zones or thresholds from physiological step tests carries unacceptably wide test-related uncertainty.

## Core Scientific & Citation Rule (Project-Wide Invariant)
- **Citations & Extended Explanations:** Every non-trivial statistical or physiological concept and every threshold/device method must include an expandable **"Extended Explanation & Literature References"** panel (or clean footer) at the bottom of its stage, citing the verified primary literature listed in the module specs. Never invent citations or DOIs.
- **Strictly Test-Related Variability Only:** All uncertainty models in this app isolate **test-related variability** (measurement devices, sampling timing, regression/model uncertainty, and protocol-induced physiological kinetics/lag). Do **NOT** mix in day-to-day biological variability (e.g., glycogen depletion, hydration, sleep, or training-status drift).
- **Methodological Neutrality Disclaimer:** Whenever piecewise linear regression (LTP2) is shown, explicitly state that it is used purely to illustrate the statistical mechanics of inflection-point estimation—and does **not** imply that alternative curve-fitting methods (e.g., Dmax, modified Dmax, fixed 4 mmol/L, log-log) solve the underlying noise and protocol-dependence problems.

## Active Multi-Page App Structure (`st.navigation` in `app.py`)
1. **Home / Overview (`views/home.py`)** — Core thesis, navigation cards, and shared glossary.
2. **Page 1 — Statistical Foundations (`views/foundations.py`)** — Reordered & upgraded per `docs/SPEC_MODULE_0_FOUNDATIONS.md` (Tab 1: Visual Linear Regression, Tab 2: Mean as Estimator, Tab 3: Extrapolation & Steep Exponential Curvature).
3. **Page 2 — Lactate Step Tests (`views/lactate.py`)** — Strictly split into **Part A (Pure Method & Statistical Uncertainty)** and **Part B (Physiological Test-Related Uncertainty by Domain + Combined Test-Related Monte Carlo)** per `docs/SPEC_MODULE_1_LACTATE.md`.
4. **Page 3 — Spiroergometry (`views/spiro.py`)** — Keep existing implementation intact and passing all tests during this update (will be refined in a subsequent pass).

## Architectural & Statistical Invariants
- **Single Source of Truth (`core/`):** All simulation, kinetics, noise, fitting, error propagation, Monte Carlo, and plotting code lives in `core/`. Both `views/` and `scripts/` import exclusively from `core/`.
- **Shared Theme (`core/theme.py`):** All color lookups use `PALETTE` from `core/theme.py`.
- **Full Covariance Propagation & Honest Student-t Intervals:** Never treat slope and intercept as independent uncertainties; always propagate the full $2\times 2$ covariance matrix and use Student-$t$ multipliers ($n-1$, $n-2$, or Welch–Satterthwaite effective dof).
- **Reproducibility:** Every stochastic function accepts an explicit `seed: int | None` using `np.random.default_rng(seed)`.
- **No Jupyter Notebooks:** Export slide-ready vector `.pdf` and 300-DPI `.png` figures via `scripts/`.
- **Cloud Compatibility:** Keep `requirements.txt` lean (`numpy`, `scipy<1.19`, `pandas`, `matplotlib`, `plotly`, `streamlit`).

## Verification
- Expand and run `pytest` (including `tests/test_ui_smoke.py` covering `PALETTE`, all `plot_*` functions, and `AppTest` across every page).
- Run `python scripts/generate_all_figures.py` and confirm clean exit and updated figures in `figures/`.