# Cycling Lab Tests — Statistical & Physiological Uncertainty in Step Testing

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cyclinglabtests-eos5lgnsmau9kwcquappeyp.streamlit.app/)

An interactive Python teaching toolkit and publication-grade figure generator examining the statistical, signal-processing, and protocol-related limitations of physiological step testing in professional cycling.

Rather than treating threshold outputs (`LT1`, `LT2`, `VT1`, `VT2`, `FATmax`) as exact point estimates for training-zone prescription, this project demonstrates how device error, sampling timing, small-sample regression, smoothing artifacts, and within-step physiological kinetics propagate into wide confidence intervals—even under controlled synthetic conditions with a known underlying curve.

> **Live App (No Installation Required):**  
> [Launch the interactive browser app](https://cyclinglabtests-eos5lgnsmau9kwcquappeyp.streamlit.app/)  
> *(Note: On Streamlit Community Cloud, the app may take ~30 seconds to wake up if it has been idle.)*

---

## Current Modules

### 1. Statistical Foundations
Builds intuition for statistical estimation before introducing physiology:
* **Visual Linear Regression & Slope Uncertainty:** Fit straight lines to $N$ noisy points (e.g., $N = 3\text{–}4$ vs. $N = 25$) to see how small sample sizes and Student-$t$ degrees of freedom widen confidence bands.
* **The Mean as an Estimator:** Interactive caterpillar plot illustrating what a 95% confidence interval actually means across repeated experiments (assuming Gaussian measurement noise).
* **Extrapolation & Steep Exponential Curvature:** Demonstrates model misspecification and confidence-band flare when fitting straight lines to an LT2-like exponential bend.

### 2. Lactate Step-Test Uncertainty Explorer
Built on a **Time** primary axis with selectable step durations (`1–8 min`) and a synced Power staircase, strictly separating **test-related statistical/device uncertainty** from **protocol-induced physiological kinetics** (excluding day-to-day biological variation):
* **Part A — Pure Method & Statistical Uncertainty:**
  * Physical device and sampling error models only: **Lactate Meter** (portable vs. lab presets), **Ergometer Power Output**, and **Time of Measurement**.
  * **LT1 & The Noise Floor:** Monte Carlo stability across common first-rise and fixed-value criteria.
  * **Piecewise Linear Fits & LT2 Propagation:** Full $2 \times 2$ covariance propagation with Welch–Satterthwaite Student-$t$ intervals compared against Monte Carlo refitting (fixed windows vs. dynamic auto-cut).
  * *Methodological note:* Piecewise two-line regression is used purely to illustrate inflection-point uncertainty and does not imply that alternative curve-fitting methods (such as Dmax or modified Dmax) resolve the underlying noise and protocol-dependence issues.
* **Part B — Physiological Test-Related Uncertainty & Combined Monte Carlo:**
  * Domain-separated within-step blood lactate kinetics (**Zone 1:** below LT1 early-lactate overshoot and settling; **Zone 2:** heavy-domain slow equilibration; **Zone 3:** severe-domain continuous upward drift) paired with intensity-dependent muscle-to-capillary efflux lag.
  * Step-duration shift analysis (`1–8 min`) and combined test-related Monte Carlo comparing Part A alone against Part A + Part B.

### 3. Spiroergometry Step-Test Explorer
Pure step-test gas-exchange simulation ($\dot{V}E$, $\dot{V}O_2$, $\dot{V}CO_2$, plus coupled $PetO_2$ and $PetCO_2$) structured around clinical CPET report views:
* **Clean Physiology & Transition Sharpness:** Configurable step kinetics, high-intensity slow component, and transition sharpness (from sharp textbook hinges to smooth physiological curves).
* **Erratic Real-World Disturbances:** Non-periodic breath-by-breath scatter, irregular breathing-pattern drift/sighs, sporadic mask leakage, and optional calibration bias or channel lag.
* **Smoothing-Window Lab:** Compare raw breath-by-breath data against trailing moving averages, centered moving averages, and Savitzky–Golay filters—tracking phase lag, lag-1 autocorrelation ($\rho_1$), and effective independent sample size ($N_{\text{eff}}$).
* **Report-Style VT1 & VT2 Analysis:** Interactive V-Slope ($\dot{V}CO_2$ vs. $\dot{V}O_2$), $\dot{V}E$ vs. $\dot{V}CO_2$, ventilatory equivalents ($\dot{V}E/\dot{V}O_2$, $\dot{V}E/\dot{V}CO_2$), $PetO_2$/$PetCO_2$, and $\text{ExCO}_2$ with adjustable fit-window boundaries and Monte Carlo repeatability.
* **FATmax Curve-Method Comparison:** Toggle between direct smoothed peaks, step-end averages, polynomial fits, and $\ge 90\%$ Fatmax zones—plus sensitivity to small $\pm 2\%$ $CO_2$ sensor calibration offsets.

*Planned future additions: Further spiroergometry refinements, Critical Power / FTP modeling limitations, and practical field-based alternatives.*

---

## Run Locally

```bash
git clone [https://github.com/DavidKneidinger/cycling_lab_tests.git](https://github.com/DavidKneidinger/cycling_lab_tests.git)
cd cycling_lab_tests
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Generate Slide Figures

All modules share standalone scripts that export vector `.pdf` and 300-DPI `.png` figures into `figures/`:

```bash
python3 scripts/generate_all_figures.py
```

## Running Tests

```bash
pip install pytest
pytest
```

## Project Structure

```text
├── app.py                             # Multi-page Streamlit entry point (st.navigation)
├── views/
│   ├── home.py                        # Overview & quick-reference glossary
│   ├── foundations.py                 # Page 1: Statistical Foundations
│   ├── lactate.py                     # Page 2: Lactate Step Tests (Part A & Part B)
│   └── spiro.py                       # Page 3: Spiroergometry Step Tests
├── core/                              # Pure Python simulation, statistics, kinetics & plotting
│   ├── theme.py                       # Shared color palette & export styling
│   ├── foundations.py                 # OLS, Student-t CIs & curvature demos
│   ├── generator.py                   # Lactate step protocol & device error models
│   ├── lactate_physiology.py          # Domain-separated within-step kinetics & efflux lag
│   ├── lt1.py                         # LT1 rules & Monte Carlo stability
│   ├── fitting.py                     # ODR/WLS fits, covariance propagation & Monte Carlo
│   ├── spiro_generator.py             # 3-gas + PetO2/PetCO2 step generator & erratic noise
│   ├── spiro_smoothing.py             # Smoothing filters, lag & N_eff diagnostics
│   ├── spiro_thresholds.py            # V-Slope, VE/VCO2, FATmax methods & Monte Carlo
│   └── plotting*.py                   # Interactive Plotly & publication Matplotlib routines
├── scripts/
│   ├── generate_foundations_figures.py
│   ├── generate_lactate_figures.py
│   ├── generate_spiro_figures.py
│   └── generate_all_figures.py
├── docs/                              # Module mathematical & methodological specifications
└── tests/                             # Statistical verification & Streamlit UI smoke tests
```

## Scientific Scope & References

All simulations isolate **test-related variability** (device error, sampling timing, regression and smoothing artifacts, and protocol-dependent kinetics) rather than day-to-day biological variation. Each analytical stage inside the app includes an expandable **Extended Explanation & Literature References** section citing the primary exercise-physiology and statistics papers behind every modeled concept and threshold definition.