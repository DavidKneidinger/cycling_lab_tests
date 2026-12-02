# Project Context: Flaws & Uncertainty in Cycling Step Testing

## Purpose
This repository builds a modular Python teaching toolkit and figure generator for a professional-level cycling sports science presentation. The goal is to demonstrate—using rigorous statistics and transparent synthetic data—why extracting training-zone thresholds (LT1, LT2, VT1, VT2) from step tests produces unacceptably wide uncertainty, even under idealized conditions.

## Strict Scope Guardrails
- **Work module by module.** Currently, ONLY implement **Module 1: Lactate Step-Test Uncertainty Explorer** (defined in `docs/SPEC_MODULE_1_LACTATE.md`).
- **Do NOT** implement spiroergometry, VO2max, Critical Power / FTP models, training-zone recommendations, or slide decks yet. Keep the architecture modular (`core/`, `app.py`, `notebooks/`) so future modules (e.g., `core/spiro.py`) can be added cleanly later.
- **Do NOT** fake or simplify statistical error bars. Every uncertainty band and confidence interval must be mathematically defensible against scrutiny from statisticians and sports scientists.

## Architectural Rules
1. **Single Source of Truth (`core/`):** All simulation, noise modeling, fitting, error propagation, and Monte Carlo logic must live in pure Python modules under `core/`.
2. **Dual Interface:** Both the interactive **Streamlit app (`app.py`)** and the **Jupyter Notebook (`notebooks/lactate_figures.ipynb`)** must import directly from `core/`—never duplicate math inside UI or notebook cells.
3. **Publication-Ready Figures:** All Matplotlib plotting functions in `core/plotting.py` must support clean vector export (`.pdf`, `.svg`) and high-DPI `.png` with legible fonts suitable for presentation slides.
4. **Reproducibility:** Every random generator and Monte Carlo call must accept an explicit `seed: int | None` (using `np.random.default_rng(seed)`).

## Statistical & Numerical Invariants (Non-Negotiable)
1. **Full Covariance Propagation:** Never treat a fitted line's slope and intercept as independent uncertainties. Always propagate the full $2 \times 2$ parameter covariance matrix $\Sigma_k$ when computing confidence bands or line-intersection uncertainty.
2. **Numerical Conditioning:** Shift the x-axis by a shared reference value $x_0 = \text{mean}(x_{\text{all}})$ before calling `scipy.odr` so both lines share a well-conditioned coordinate system, then shift the intersection back ($x^* = x_0 + u^*$).
3. **`scipy.odr` Covariance Scaling:** Explicitly verify how `scipy.odr.Output.cov_beta` relates to `res_var` and `sd_beta` in unit tests. Support toggling between:
   - *Lack-of-fit scaled covariance* ($\Sigma_k = \text{cov\_beta}_k \cdot \max(1.0, \text{res\_var}_k)$) — default, preventing both underestimation of curvature misfit and artificial shrinkage below analyzer noise on lucky draws.
   - *Pure measurement covariance* ($\Sigma_k = \text{cov\_beta}_k$).
4. **Honest Small-Sample Intervals:** Support toggling between $1\sigma$ and true $95\%$ confidence intervals using the Student-$t$ distribution ($n_k - 2$ dof for single lines; Welch–Satterthwaite effective dof for the LT2 intersection).
5. **Graceful Edge-Case Handling:** In Monte Carlo runs, explicitly detect and count degenerate draws (e.g., $m_1 \ge m_2$ or intersection outside the test power range) instead of crashing or silently dropping them.

## Tech Stack & Verification
- Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`, `plotly`, `streamlit`, `jupyter`, `pytest`.
- Always write and run `pytest` unit tests in `tests/` verifying all mathematical formulas before finishing.
- Verify that `streamlit run app.py` launches cleanly without warnings/errors and that `notebooks/lactate_figures.ipynb` executes end-to-end cleanly.
