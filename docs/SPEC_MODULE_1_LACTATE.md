# Module 1 Specification (v2): Lactate Step-Test Uncertainty Explorer

## Goal
Strictly separate **test-related statistical/device uncertainty (Part A)** from **test-related physiological kinetics uncertainty across intensity domains (Part B)**, always working on a **Time (s / min)** primary axis with selectable step length and synced Power staircase, and finish with a combined purely test-related Monte Carlo evaluation.

## Critical Structural & Scientific Rules
1. **Time on the X-Axis:** All primary lactate step-test plots use **Time** on the horizontal axis (with step length configurable: `1, 2, 3, 4, 5, 6, 8 min`, default `3 min`) paired with the synced Power staircase panel below.
2. **Strictly Test-Related Variability Only:** Exclude day-to-day biological/glycogen/hydration variation. Only model test-related error sources:
   - **Device & Sampling Errors (Part A):** Lactate meter error, ergometer power output error, and time-of-measurement error.
   - **Protocol-Induced Physiological Dynamics (Part B):** Domain-specific within-step lactate kinetics (Below LT1, Between LT1–LT2/MLSS, Above LT2/MLSS) plus the **established intensity-dependent muscle-to-capillary lag** (transmembrane efflux saturation / declining exchange rate $\gamma_1$). Do NOT include speculative/unestablished lag toggles in the simulator.
3. **Strict Separation of Part A vs. Part B:** Present the Lactate page as two clearly separated tracks (e.g., top-level segmented control or clear mode selector):
   - **Part A — Pure Method & Statistical Uncertainty** (static idealized curve + device/sampling errors + LT1 & LTP2 statistics).
   - **Part B — Physiological Test-Related Uncertainty & Combined Monte Carlo** (domain-by-domain kinetics explorer + step-length shift + combined Part A + Part B test-related Monte Carlo).
4. **Explicit Methodological Note on Piecewise Line Fitting:** Include a clear, visible callout box in Part A (and Part B) stating:
   > **Methodological Note:** Piecewise two-line regression (LTP2; Hofmann et al., 1997; Binder et al., 2008) is used here purely to illustrate how noise, small sample sizes, and protocol design propagate into threshold estimates. This does **not** mean coaches should switch to alternative mathematical definitions such as **Dmax** (Cheng et al., 1992), **modified Dmax** (Bishop et al., 1998), fixed 4 mmol/L, or log-log models—all curve-based threshold methods inherit the same underlying measurement noise, curve-shape sensitivity, and stage-duration bias (Faude et al., 2009; Jamnick et al., 2018).

---

## Code Modules
- `core/generator.py` — Static true curve + pure step protocol on **Time** axis + device-only noise engine (**Lactate Meter**, **Ergometer Power**, **Sampling Time**).
- `core/lactate_physiology.py` *(new)* — Purely test-related domain-separated physiological model (Zone 1: `< LT1`, Zone 2: `LT1–MLSS`, Zone 3: `> MLSS`) + established intensity-dependent muscle-to-capillary lag ODE + step-duration sampling simulator.
- `core/lt1.py` — LT1 detection criteria & Monte Carlo stability.
- `core/fitting.py` — ODR/WLS piecewise linear fits, full $2\times 2$ covariance propagation, Welch–Satterthwaite Student-$t$ CI, auto-cut, and Monte Carlo engines (both Part A pure-method MC and Part B combined test-related MC).
- `core/plotting.py` — Time-axis dual-panel Plotly & publication Matplotlib plots for Part A and Part B.
- `views/lactate.py` — Cleanly separated **Part A** and **Part B** Streamlit interface with **Extended Explanation & Literature References** at the bottom of every stage.
- `scripts/generate_lactate_figures.py` — Exports `.pdf` and `.png` slide figures into `figures/lactate/`.

---

## PART A — Pure Method & Statistical Uncertainty (Static Underlying Curve)

### Global Protocol Controls (Time Axis)
- `start_power_w` (default `110` W, range `60–160` W)
- `step_increment_w` (default `30` W; presets `20 W`, `30 W`, `40 W`)
- `step_duration_s` (default `180` s = `3 min`; presets `60 s (1 min)`, `180 s (3 min)`, `240 s (4 min)`, `360 s (6 min)`, `480 s (8 min)`)
- `max_power_w` (default `440` W)
- Primary horizontal axis across all plots: **Time (min or s)** with synced **Power (W)** staircase underneath.

### Device & Sampling Error Controls ONLY (Part A)
Remove abstract generic noise-mode selectors and replace with the three concrete physical measurement sources:
1. **Lactate Meter Error:**
   - Selectable device presets based on Bonaventura et al. (2015):
     - *Portable handheld meter (typical)*: baseline SD `0.15` mmol/L + relative CV `3.5%`
     - *Lab reference analyzer*: baseline SD `0.05` mmol/L + relative CV `1.5%`
     - *Custom*: sliders for baseline SD (`0.00–0.40` mmol/L) and relative CV (`0%–8%`)
   - Combined meter SD at concentration $L$: $\sigma_{\text{meter}}(L) = \sqrt{\sigma_0^2 + (\text{CV}\cdot L)^2}$.
2. **Ergometer Power Output Error:**
   - Selectable ergometer accuracy (`0%` to `4%`, default `2.0%` above 100 W / `±2 W` below 100 W — matching Lode Excalibur Sport & Cyclus2 specifications).
   - Modeled physically: actual delivered step power $P_{\text{actual},i} = P_{\text{target},i} + \mathcal{N}(0, \sigma_{P,i}^2)$, so the athlete's true lactate is evaluated at $P_{\text{actual},i}$ while the lab records nominal $P_{\text{target},i}$ (and $\sigma_P$ also maps to equivalent x/y uncertainty).
3. **Time of Measurement Error ($\sigma_t$):**
   - Sampling timing jitter in seconds (`0` to `20` s, default `5` s): blood drop taken slightly early or late relative to nominal step end $t_i$, feeding directly into `sx = sigma_t` in ODR (and into exact sampling time $t_i + \mathcal{N}(0, \sigma_t^2)$ in Part B when within-step lactate is changing!).

### Part A Stages (5 Progressive Tabs)
1. **A1 — Raw Step Test (Time + Power):** Measured lactate vs. Time (top) + Power staircase (bottom); toggle to reveal static true curve $L_{\text{true}}(P)$ (with initial low-intensity dip).
2. **A2 — Measurement Device & Sampling Uncertainty:** Error bars from Lactate Meter + Ergometer Power + Sampling Time; **"Re-run Same Athlete"** button and "Overlay 5 repeated tests" toggle.
3. **A3 — LT1 & The Noise Floor:** Selectable LT1 definitions (`Rise above first step`, `Rise above minimum`, `Fixed 2.0 mmol/L`) + Monte Carlo spread histogram across 500 identical tests.
4. **A4 — Piecewise Line Fits (Illustrative Method):** Manual range sliders for Line 1 and Line 2 + Auto-cut button; shaded 95% CI bands; live table (`n`, `dof`, `t-multiplier`, `slope ± CI`, `intercept ± CI`); **explicit methodological disclaimer box** regarding Dmax / modified Dmax / other methods.
5. **A5 — Pure Statistical & Device LT2 Uncertainty:** Analytical full-covariance propagation (Welch–Satterthwaite Student-$t$ 95% CI vs. 1σ) + Monte Carlo fan & histogram (`Fixed windows` vs. `Re-run auto-cut each draw`), strictly isolating Part A uncertainty.

---

## PART B — Physiological Test-Related Uncertainty (Strictly Separated by Domain)

### Domain-Separated Physiological Kinetics Model (`core/lactate_physiology.py`)
Model continuous time-resolved capillary blood lactate $L_{\text{blood}}(t)$ at 1-second resolution across the exact step protocol using **two physically grounded components** — strictly test-related, with explicit separate controls for each intensity domain:

#### 1. Intramuscular / Metabolic Lactate Generation & Clearance by Domain (Zone)
Define known true domain boundaries (`lt1_true_w = 230 W`, `mlss_true_w = 320 W`, configurable):
- **Zone 1 — Below LT1 (Moderate Domain, $P \le P_{\text{LT1}}$):**
  - Models the **"early lactate" transient overshoot** caused by faster glycolytic activation ($\tau_{\text{glyc}} \approx 10\text{ s}$) than mitochondrial $\dot{V}O_2$ adjustment ($\tau_{O_2} \approx 30\text{ s}$) at step onset (di Prampero, 1981).
  - After jumping to a new moderate step, muscle/blood lactate briefly spikes by an adjustable **Zone 1 overshoot amplitude** (`z1_overshoot_mmol`, default `0.30` mmol/L, slider `0.0–0.8`), then decays exponentially back toward its low equilibrium with an adjustable **Zone 1 clearance/settling time constant** (`z1_settle_tau_s`, default `150` s, slider `60–300` s).
- **Zone 2 — Between LT1 and LT2/MLSS (Heavy Domain, $P_{\text{LT1}} < P \le P_{\text{MLSS}}$):**
  - Lactate approaches an elevated true steady-state value $L_{\text{ss}}(P)$ (rising smoothly from ~1.3 to ~3.5 mmol/L), **without** reaching equilibrium inside short 1–3 min steps (Foxdal et al., 1996; Jamnick et al., 2018).
  - Controlled by an adjustable **Zone 2 equilibration time constant** (`z2_equil_tau_s`, default `240` s — ~6–10 min to approach steady state, slider `60–420` s) plus optional modest early transient.
- **Zone 3 — Above LT2/MLSS (Severe Domain, $P > P_{\text{MLSS}}$):**
  - **No steady state exists** (Jones et al., 2019; Foxdal et al., 1996): blood lactate rises continuously throughout the entire step at a rate proportional to excess power above MLSS:
    $$\frac{dL_{\text{prod}}}{dt} \propto \alpha_{\text{sev}} \cdot \left(\frac{P - P_{\text{MLSS}}}{30\text{ W}}\right)^{\gamma}$$
  - Controlled by adjustable **Zone 3 accumulation rate** (`z3_drift_rate_per_min`, default `0.45` mmol/L/min per 30 W above MLSS, slider `0.15–1.0`).

#### 2. Established Muscle-to-Capillary Transport Lag (Single Established Model — No Speculative Toggles)
Model capillary blood lactate $L_{\text{blood}}(t)$ via first-order compartment exchange from the muscle compartment $L_{\text{muscle}}(t)$:
$$\frac{dL_{\text{blood}}}{dt} = \frac{L_{\text{muscle}}(t) - L_{\text{blood}}(t)}{\tau_{\text{lag}}(P)}$$
where the **established intensity-dependent lag time constant** $\tau_{\text{lag}}(P)$ increases with intensity due to saturable sarcolemmal lactate efflux ("translocation hindrance"; Jorfeldt et al., 1978) and work-rate-dependent decline in the exchange velocity constant $\gamma_1$ (Freund et al., 1986, 1989; Goodwin et al., 2007), which outweighs the smaller (~15–20 s) reduction in vascular transit time from higher cardiac output:
$$\tau_{\text{lag}}(P) = \tau_{\text{lag,base}} + \Delta\tau_{\text{efflux}} \cdot \text{sigmoid}\!\left(\frac{P - P_{\text{MLSS}}}{45\text{ W}}\right)$$
- Default established parameters: $\tau_{\text{lag,base}} = 40\text{ s}$ at low intensity, rising smoothly to $\approx 130\text{ s}$ ($\Delta\tau_{\text{efflux}} = 90\text{ s}$) in the severe domain (both exposed as fine-tuning sliders inside the Zone/Lag controls, with clear documentation that this reflects the established Freund/Jorfeldt efflux slowdown).

### Part B Stages (3 Progressive Tabs)
1. **B1 — Domain-by-Domain Kinetics Explorer (Below LT1 | Between LT1–MLSS | Above MLSS):**
   - **Three clearly separated zone control columns / expanders** (Zone 1: Below LT1, Zone 2: Heavy Domain, Zone 3: Above MLSS + Established Efflux Lag).
   - **Top Interactive Plot (Single-Step Zoom by Zone):** Side-by-side 3-panel plot showing continuous $L_{\text{blood}}(t)$ over 0–10 minutes of constant load in **Zone 1**, **Zone 2**, and **Zone 3**, with a vertical marker at the user's selected **step duration** (e.g., 1 min vs. 3 min vs. 6 min) and shaded sampling-time window $\pm\sigma_t$ — making it visually unmistakable how early vs. late sampling behaves *oppositely* below vs. above MLSS.
   - **Bottom Interactive Plot (Full Step Test — Zero Device Noise):** Continuous $L_{\text{blood}}(t)$ across the entire step test vs. Time (with Power staircase below) + sampled end-of-step dots, plus an overlay comparing the sampled lactate-vs-power curve at **1-min vs. 3-min vs. 6-min** step durations (showing systematic horizontal threshold shift purely from protocol duration, matching Jamnick et al., 2018 & Foxdal et al., 1996).
2. **B2 — How Domain Kinetics Shift LT1 & LT2 (Zero Noise vs. Sampling Timing):**
   - Interactive **Step Length slider (`60 s` to `480 s`)** showing live how the exact same athlete's detected LT1 and LT2 (W) shift systematically as step length changes, and how **Time of Measurement error ($\sigma_t$)** now interacts with the non-flat within-step slope (especially above MLSS where taking the blood sample 15 s late reads noticeably higher lactate).
   - Includes a clean summary curve: **Estimated LT2 (W) vs. Step Duration (1–8 min)** compared against the horizontal dashed line for true MLSS.
3. **B3 — Combined Total Test-Related Uncertainty (Monte Carlo: Part A vs. Part A + Part B):**
   - Purely test-related Monte Carlo (`n_sim = 500`, slider `100–1000`) comparing side-by-side on the exact same athlete & chosen step protocol:
     1. **Part A Only (Pure Method + Device Statistics):** Static curve + Lactate Meter + Ergometer Power + Statistical/Window uncertainty.
     2. **Part A + Part B (Full Test-Related Uncertainty):** Domain kinetics + Established efflux lag + Sampling-time interaction ($\sigma_t$ sampling along moving $L_{\text{blood}}(t)$) + Lactate Meter + Ergometer Power + Statistical/Window uncertainty.
   - Shows overlaid LT1 and LT2 power distributions, **bias relative to true LT1/MLSS**, **95% total test-related spread (W)**, and a clear breakdown of **systematic protocol bias** vs. **random sampling/statistical spread** — plus the methodological disclaimer that switching to Dmax / modified Dmax does not remove either source.

---

## Verified Citations Required Across Stages (Use Exactly These)
- **LT1 & Threshold Definitions:**
  - Faude, O., Kindermann, W., & Meyer, T. (2009). Lactate threshold concepts: how valid are they? *Sports Medicine*, 39(6), 469–490.
  - Jamnick, N. A., Botella, J., Pyne, D. B., & Bishop, D. J. (2018). Manipulating graded exercise test variables affects the validity of the lactate threshold and $\dot{V}O_{2\text{peak}}$. *PLoS ONE*, 13(7), e0199794.
- **Piecewise Linear LTP1 / LTP2:**
  - Hofmann, P., Pokan, R., von Duvillard, S. P., Seibert, F. J., Zweiker, R., & Schmid, P. (1997). Heart rate performance curve during incremental cycle ergometer exercise in healthy young male subjects. *Medicine & Science in Sports & Exercise*, 29(6), 762–768.
  - Binder, R. K., Wonisch, M., Corra, U., Cohen-Solal, A., Vanhees, L., Saner, H., & Schmid, J. P. (2008). Methodological approach to the first and second lactate threshold in incremental cardiopulmonary exercise testing. *European Journal of Cardiovascular Prevention & Rehabilitation*, 15(6), 726–734.
- **Alternative Threshold Methods Disclaimer (Dmax / ModDmax):**
  - Cheng, B., Kuipers, H., Snyder, A. C., Keizer, H. A., Jeukendrup, A., & Hesselink, M. (1992). A new approach for the determination of ventilatory and lactate thresholds. *International Journal of Sports Medicine*, 13(7), 518–522.
  - Bishop, D., Jenkins, D. G., & Mackinnon, L. T. (1998). The relationship between plasma lactate parameters, $W_{\text{peak}}$ and 1-h cycling performance in women. *Medicine & Science in Sports & Exercise*, 30(8), 1270–1275.
- **Measurement Device Errors:**
  - Bonaventura, J. M., Sharpe, K., Knight, E., Fuller, K. L., Tanner, R. K., & Gore, C. J. (2015). Reliability and accuracy of six hand-held blood lactate analysers. *Journal of Sports Science & Medicine*, 14(1), 203–214.
  - Ergometer workload accuracy specification: Lode Excalibur Sport & Cyclus2 ($\pm 2\%$ above 100 W; $\pm 2$ W below 100 W).
- **Physiological Kinetics, Step Duration & MLSS:**
  - di Prampero, P. E. (1981). Energetics of muscular exercise. *Reviews of Physiology, Biochemistry and Pharmacology*, 89, 143–222.
  - Foxdal, P., Sjödin, A., & Sjödin, B. (1996). Comparison of blood lactate concentrations obtained during incremental and constant intensity exercise. *International Journal of Sports Medicine*, 17(5), 360–365.
  - Bentley, D. J., Newell, J., & Bishop, D. (2007). Incremental exercise test design and analysis: implications for performance diagnostics in endurance athletes. *Sports Medicine*, 37(7), 575–586.
  - Jones, A. M., Burnley, M., Black, M. I., Poole, D. C., & Vanhatalo, A. (2019). The maximal metabolic steady state: redefining the 'gold standard'. *Journal of Physiology*, 597(17), 4429–4441.
- **Muscle-to-Blood Efflux Lag & Compartmental Kinetics:**
  - Jorfeldt, L., Juhlin-Dannfelt, A., & Karlsson, J. (1978). Lactate release in relation to tissue lactate in human skeletal muscle during exercise. *Journal of Applied Physiology*, 44(3), 350–352.
  - Freund, H., Oyono-Enguelle, S., Heitz, A., Marbach, J., Ott, C., Zouloumian, P., & Lampert, E. (1986). Work rate-dependent lactate kinetics after exercise in humans. *Journal of Applied Physiology*, 61(3), 932–939.
  - Freund, H., Oyono-Enguelle, S., Heitz, A., Marbach, J., Ott, C., & Gartner, M. (1989). Effect of exercise duration on lactate kinetics after short muscular exercise. *European Journal of Applied Physiology*, 58(5), 534–542.
  - Goodwin, M. L., Harris, J. E., Hernández, A., & Gladden, L. B. (2007). Blood lactate measurements and analysis during exercise: a guide for clinicians. *Journal of Diabetes Science and Technology*, 1(4), 558–569.

---

## Slide-Figure Scripts (`scripts/generate_lactate_figures.py`)
Update to generate crisp `.pdf` and 300-DPI `.png` figures in `figures/lactate/`:
1. Part A figures on Time + Power staircase (raw test, device/sampling uncertainty, LT1 noise floor, piecewise fits + disclaimer, pure statistical/device LT2 analytical & MC).
2. Part B figures:
   - `fig_b1_zone_kinetics` — 3-panel Zone 1 (<LT1), Zone 2 (Heavy), Zone 3 (>MLSS) within-step blood lactate traces over 0–10 min.
   - `fig_b2_step_duration_shift` — Full continuous $L_{\text{blood}}(t)$ + LT2 vs. Step Duration (1–8 min) showing systematic protocol bias against true MLSS.
   - `fig_b3_combined_test_mc` — Side-by-side Monte Carlo comparison of Part A (Pure Statistics/Devices) vs. Part A + Part B (Full Test-Related Uncertainty).