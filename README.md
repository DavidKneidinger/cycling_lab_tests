# Cycling Lab Tests — Statistical Uncertainty & Flaws in Step Testing

An interactive Python toolkit and figure generator examining the statistical and methodological limitations of physiological step testing in professional cycling.

Instead of treating threshold outputs (LT1, LT2, VT1, VT2) as exact point estimates for training-zone prescription, this project demonstrates how measurement noise, curve shape, step protocol design, and regression assumptions propagate into wide confidence intervals—even under idealized synthetic conditions.

## Current Modules

### Module 1: Lactate Step-Test Uncertainty Explorer
An interactive 5-stage walkthrough built on a known smooth underlying athlete curve (including the low-intensity initial dip):
1. **Raw Step Test** — Inspect sampled lactate data across configurable step protocols (e.g., 1 min / 20 W vs. 3 min / 30 W).
2. **Measurement Uncertainty** — Explore fixed absolute SD, relative CV, combined error, and timing uncertainty with repeated tests of the exact same athlete.
3. **LT1 & The Noise Floor** — Quantify how analyzer noise and the initial dip spread LT1 detections across multiple steps via Monte Carlo simulation.
4. **Piecewise Linear Fitting** — Add/remove individual points on Line 1 and Line 2 to observe how small sample sizes and lack-of-fit widen single-line confidence bands.
5. **LT2 Error Propagation** — Compare analytical covariance propagation (full $2\times 2$ covariance + Welch–Satterthwaite Student-$t$ CI) against Monte Carlo refitting (fixed windows vs. dynamic auto-cut).

*Planned future modules: Spiroergometry (VT1/VT2 smoothing & inflection uncertainty), Critical Power / FTP model flaws, and practical alternatives.*

## Live App (No Installation Required)

> Once deployed on Streamlit Community Cloud, add your live link here:
> `https://cycling-lab-tests.streamlit.app`

## Run Locally

```bash
git clone [https://github.com/DavidKneidinger/cycling_lab_tests.git](https://github.com/DavidKneidinger/cycling_lab_tests.git)
cd cycling_lab_tests
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
