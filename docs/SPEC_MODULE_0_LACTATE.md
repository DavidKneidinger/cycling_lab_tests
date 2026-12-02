# Module 0 Specification: Foundations — Estimators, Linear Regression & Confidence Intervals

## Goal
Give coaches and sports scientists an intuitive, visual foundation *before* touching physiology. Explain two core ideas without heavy distribution theory (simply noting the standard assumption of Gaussian measurement noise):
1. A measured average or fitted line is an **estimator**, not the true value.
2. What a **95% confidence interval** actually means—and why fitting a straight line to only 3–5 noisy points produces massive uncertainty.

## Code Modules
- `core/foundations.py` — Pure Python simulation and exact OLS / Student-$t$ CI calculations.
- `core/plotting_foundations.py` (or section in `core/plotting.py`) — Plotly + Matplotlib figures.
- `views/foundations.py` — Interactive Streamlit page.
- `scripts/generate_foundations_figures.py` — Exports slide-ready PDF/PNG figures into `figures/foundations/`.

## Interactive Sections (3 Progressive Tabs)

### Tab 1 — The Mean as an Estimator
- **Setup:** Imagine a single true value $\mu_{\text{true}}$ (default `2.0`, e.g., a single true lactate concentration) measured $N$ times (`N` slider: `2` to `30`, default `4`) with Gaussian measurement noise $\sigma$ (slider: `0.05` to `0.50`, default `0.20`).
- **Visual 1 (Single Experiment):** Dot plot of the $N$ measurements, the computed sample mean $\bar{x}$, its 95% confidence interval $\bar{x} \pm t_{0.975,\, N-1}\frac{s}{\sqrt{N}}$, and a toggle *"Reveal true value $\mu_{\text{true}}$"*.
- **Visual 2 ("What 95% CI Actually Means" — Caterpillar Plot):**
  - Button **"Repeat experiment 50 times"** (slider: `20–100` repeats).
  - Plots 50 horizontal 95% CI bars stacked vertically against the true vertical line $\mu_{\text{true}}$.
  - Bars that capture $\mu_{\text{true}}$ are colored green/blue; bars that miss it are colored red.
  - Clear readout: *"47 of 50 intervals (94%) captured the true value — a 95% CI does NOT mean the true value is sitting at the middle of your one test; it describes how reliable the procedure is across repeated tests."*
  - Explicitly note in a brief callout that the formula assumes independent Gaussian noise.

### Tab 2 — Fitting a Straight Line to $N$ Points
- **Setup:** True linear function $y_{\text{true}}(x) = m_{\text{true}} x + b_{\text{true}}$ (default $m = 0.5$, $b = 1.0$ over $x \in [0, 10]$).
- **Controls:**
  - Number of points $N$ (slider `3` to `30`, quick preset buttons: **`N = 3`**, **`N = 4`**, **`N = 10`**, **`N = 25`**).
  - Gaussian noise $\sigma$ (slider `0.05` to `1.5`, default `0.5`).
  - Confidence level selector (`68% (~1σ)`, `90%`, `95%`, `99%`).
  - Toggle *"Reveal true line"* and button **"Draw new sample"**.
- **Visual:**
  - Scatter points, OLS fitted line, and shaded **95% confidence band for the mean line**:
    $$\hat{y}(x) \pm t_{1-\alpha/2,\, N-2} \cdot s_e \sqrt{\frac{1}{N} + \frac{(x - \bar{x})^2}{\sum (x_i - \bar{x})^2}}$$
  - Optional checkbox: *"Overlay 40 repeated fits (same true line, new noise)"* showing the fan of plausible lines tilting wildly when $N = 3$ or $4$.
  - Live readout table: True vs. Estimated Slope $\pm$ CI, Intercept $\pm$ CI, `dof = N - 2`, and `Student-t multiplier` (highlighting that $t_{0.975, 1} = 12.71$ at $N=3$ and $t_{0.975, 2} = 4.30$ at $N=4$ vs. $2.05$ at $N=30$).

### Tab 3 — Why Extrapolation & Curvature Break Linear Fits (Bridge to Step Tests)
- **Setup:** Same interactive $N$-point fitter, plus two toggles that directly set up Pages 2 and 3:
  1. **Extrapolation demo:** Extend the x-axis slightly beyond the sampled points to show the hyperbolic confidence band flaring outward (exactly what happens when two fitted lines intersect near or beyond the edge of their fit windows).
  2. **Hidden curvature slider (`curvature` $k \ge 0$):** True curve becomes $y_{\text{true}}(x) = b + m x + k x^2$, showing how fitting a straight line to a gently curved function inflates residual error and creates systematic bias depending on which points you pick.
