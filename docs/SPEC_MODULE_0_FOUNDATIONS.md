# Module 0 Specification (v2): Statistical Foundations — Regression, Estimators & Curvature

## Goal
Give coaches and sports scientists an intuitive visual foundation before entering lactate and spiroergometry diagnostics—starting directly with visual linear regression, then explaining what a sample mean and 95% confidence interval actually mean (noting the standard Gaussian noise assumption without heavy distribution derivations), and finishing with extrapolation and strong LT2-like exponential curvature.

## Code Modules
- `core/foundations.py` — Pure Python OLS, Student-$t$ CIs, mean estimator caterpillar simulation, and steep exponential-curvature generator.
- `core/plotting_foundations.py` — Plotly + Matplotlib figures using `core.theme.PALETTE`.
- `views/foundations.py` — 3-tab Streamlit page with **Extended Explanation & Literature References** at the bottom of each tab.
- `scripts/generate_foundations_figures.py` — Exports `.pdf` and `.png` slide figures into `figures/foundations/`.

---

## Interactive Tabs (Exact Order)

### Tab 1 — Fitting a Straight Line & Visual Slope Uncertainty *(Moved to First)*
- **Setup:** True linear function $y_{\text{true}}(x) = m_{\text{true}} x + b_{\text{true}}$ (default $m = 0.5$, $b = 1.0$ over $x \in [0, 10]$).
- **Controls:**
  - Number of points $N$ (slider `3–30`, quick presets: **`N = 3`**, **`N = 4`**, **`N = 10`**, **`N = 25`**; default `N = 4` to immediately mirror a 3-min step segment).
  - Gaussian measurement noise $\sigma$ (slider `0.05–1.50`, default `0.50`).
  - Confidence level selector (`68% (~1σ)`, `90%`, `95%`, `99%`).
  - Toggle *"Reveal true line"*, toggle *"Overlay 40 repeated fits (same true line, new noise)"*, and **"Draw new sample"** button.
- **Visual & Metrics:**
  - Scatter points, OLS fitted line, and exact shaded confidence band for the mean regression line:
    $$\hat{y}(x) \pm t_{1-\alpha/2,\, N-2}\cdot s_e \sqrt{\frac{1}{N} + \frac{(x - \bar{x})^2}{\sum (x_i - \bar{x})^2}}$$
  - Live metric readout: True vs. Estimated Slope $\pm$ CI, Intercept $\pm$ CI, `dof = N - 2`, and `Student-t multiplier` ($t_{0.975,1}=12.71$, $t_{0.975,2}=4.30$ vs. $2.05$ at $N=30$).
- **Extended Explanation & Citations (Bottom Expander):**
  - Explain why slope and intercept are coupled estimators and why small $N$ explodes the band via both lower precision and heavier Student-$t$ tails (assuming independent Gaussian errors).
  - Cite:
    - Working, H., & Hotelling, H. (1929). Applications of the theory of error to the interpretation of trends. *Journal of the American Statistical Association*, 24(165A), 73–85.
    - Draper, N. R., & Smith, H. (1998). *Applied Regression Analysis* (3rd ed.). Wiley.

### Tab 2 — The Mean as an Estimator & What a 95% CI Means *(Moved to Second)*
- **Setup:** Single true value $\mu_{\text{true}}$ (default `2.0`) measured $N$ times (slider `2–30`, default `4`) under Gaussian noise $\sigma$ (slider `0.05–0.50`, default `0.20`).
- **Visual 1 (Single Test):** Dot plot of $N$ measurements, sample mean $\bar{x}$, 95% CI $\bar{x} \pm t_{0.975,\, N-1}\frac{s}{\sqrt{N}}$, toggle *"Reveal true value $\mu_{\text{true}}$"*.
- **Visual 2 (Caterpillar Plot — Repeated Experiments):** Button **"Repeat experiment 50 times"** (slider `20–100`). Horizontal 95% CI bars colored green/navy when capturing $\mu_{\text{true}}$ and crimson when missing it, with exact capture-rate readout.
- **Clear Callout:** Explicitly state that $\bar{x}$ is an *estimator*, not the true value; briefly note that the interval assumes Gaussian measurement noise without diving into distribution theory.
- **Extended Explanation & Citations (Bottom Expander):**
  - Clarify the frequentist meaning of a 95% CI vs. the common misinterpretation that the true value sits at the center of one test.
  - Cite:
    - Student [Gosset, W. S.] (1908). The probable error of a mean. *Biometrika*, 6(1), 1–25.
    - Neyman, J. (1937). Outline of a theory of statistical estimation based on the classical theory of probability. *Philosophical Transactions of the Royal Society A*, 236(767), 333–380.

### Tab 3 — Extrapolation & Steep Exponential Curvature (Bridge to LT2)
- **Setup:** True underlying curve with a **strongly bent exponential rise** mimicking blood lactate around LT2:
  $$y_{\text{true}}(x) = 0.9 + 0.08 x + k \cdot \exp(0.55 \cdot (x - 5.0))$$
  (with adjustable curvature amplitude slider `k`, default `0.35`, range `0.0–0.8`, producing a visually pronounced J-shaped bend from ~1.0 to ~6.5+ across $x \in [0, 10]$—much more bent than a mild quadratic!).
- **Controls:**
  - Selectable fit window `[x_min, x_max]` (highlighting included vs. excluded points) + extrapolation distance slider.
  - Toggle *"Show residual lack-of-fit"* and *"Reveal true exponential curve"*.
- **Visual:** Clearly shows two effects simultaneously:
  1. Fitting a straight line to a steep exponential bend creates systematic bias and inflated residual variance depending on which few points are included.
  2. Extending the line even slightly outside the sampled points causes the hyperbolic confidence band to flare rapidly—directly previewing why intersecting two lines at LT2 amplifies uncertainty.
- **Extended Explanation & Citations (Bottom Expander):**
  - Connect model misspecification (linear fit to nonlinear/exponential data) and extrapolation variance directly to incremental step-test threshold models.
  - Cite:
    - Draper, N. R., & Smith, H. (1998). *Applied Regression Analysis* (3rd ed.). Wiley.
    - Bentley, D. J., Newell, J., & Bishop, D. (2007). Incremental exercise test design and analysis: implications for performance diagnostics in endurance athletes. *Sports Medicine*, 37(7), 575–586.