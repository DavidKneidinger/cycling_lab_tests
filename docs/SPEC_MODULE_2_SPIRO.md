# Module 2 Specification (v2): Spiroergometry Step-Test Uncertainty Explorer

## Goal
Replicate the real-world clinical/lab spiroergometry analysis layout (Cortex MetaMax / MetaSoft style: V-Slope, VE vs. VCO2, ventilatory equivalents, PetO2/PetCO2, ExCO2, and FATmax) on realistic synthetic pure step-test data—showing how erratic non-periodic disturbances, smoothing windows, fit-window selection, and stoichiometric fragility create wide uncertainty in VT1, VT2, and FATmax.

## Code Modules
- `core/spiro_generator.py` — Pure step-test protocol (with 60 s rest baseline), physiologically realistic 3-gas + $PetO_2$/$PetCO_2$ generator with slow component & configurable transition sharpness, and calibrated erratic non-periodic disturbances.
- `core/spiro_smoothing.py` — Smoothing methods (Raw, Trailing MA, Centered MA, Savitzky–Golay), lag estimation, lag-1 autocorrelation ($\rho_1$), and effective sample size ($N_{\text{eff}}$).
- `core/spiro_thresholds.py` — Piecewise linear VT1 (V-Slope) and VT2 ($\dot{V}E$ vs. $\dot{V}CO_2$) with user-selectable fit windows (grey excluded vs. colored active points), full covariance CI (comparing naive $N$ vs. autocorrelation-adjusted $N_{\text{eff}}$), FATmax curve methods, and Monte Carlo engine.
- `core/plotting_spiro.py` — Report-style Plotly + publication Matplotlib plots matching MetaSoft Pages 13, 14, 15, and 17.
- `views/spiro.py` — 5-stage interactive Streamlit page with gas-exchange reference guide.
- `scripts/generate_spiro_figures.py` — Standalone slide-figure generator exporting `.pdf` and `.png` into `figures/spiro/`.

---

## 1. Clear Physiological Signal Reference Card (Top of Page 3)
Include a clean coach-friendly reference card explaining the measured & derived signals:
- **$\dot{V}E$ (Minute Ventilation, L/min):** Total air breathed per minute. Scales linearly with $\dot{V}CO_2$ below VT2 (~24 L air per L $CO_2$), then accelerates steeply above VT2 (respiratory compensation).
- **$\dot{V}O_2$ (Oxygen Uptake, L/min):** Oxygen consumed per minute for aerobic ATP production. Scales nearly linearly with power, plus a gradual upward slow component at heavy/severe steps.
- **$\dot{V}CO_2$ (Carbon Dioxide Output, L/min):** $CO_2$ exhaled from aerobic fuel oxidation plus extra non-metabolic $CO_2$ released when bicarbonate buffers rising $H^+$ above VT1.
- **$PetO_2$ & $PetCO_2$ (End-Tidal $O_2$ / $CO_2$, mmHg):** Partial pressures at the end of exhalation reflecting alveolar gas exchange. At **VT1**, $PetO_2$ hits its minimum and rises while $PetCO_2$ stays flat (isocapnic buffering). At **VT2**, hyperventilation blows off $CO_2$ and $PetCO_2$ drops sharply.
- **Derived Diagnostic Signals:** **V-Slope** ($\dot{V}CO_2$ vs. $\dot{V}O_2$), **Ventilatory Equivalents** ($\dot{V}E/\dot{V}O_2$, $\dot{V}E/\dot{V}CO_2$), **Excess $CO_2$** ($\text{ExCO}_2 = \dot{V}CO_2(\text{RER}-1)$), **RER** ($\dot{V}CO_2/\dot{V}O_2$), and **Fat / CHO Oxidation** (Jeukendrup & Wallis stoichiometry).

---

## 2. Realistic Pure Step-Test Physiology (`core/spiro_generator.py`)

### Protocol (Pure Step Test + 60 s Rest Baseline)
- **Resting baseline:** `rest_duration_s = 60` s at `0 W` (toggleable ON by default so $\dot{V}E/\dot{V}O_2$, $\dot{V}E/\dot{V}CO_2$, and $PetO_2$ show the exact early drop from rest seen in real CPET reports).
- **Pure step test:**
  - `start_power_w = 110` W
  - `step_increment_w = 30` W (presets: `20 W`, `30 W`, `40 W`)
  - `step_duration_s = 180` s (presets: `60 s`, `180 s`, `300 s`)
  - `max_power_w = 440` W (12 steps: `110..440 W` → 3–4 full steps above `vt2_true_w = 330 W`, ensuring a clear upper hyperventilation branch just like Page 15).
- **True thresholds (configurable):** `vt1_true_w = 240` W, `vt2_true_w = 330` W.
- **Variable breath-by-breath time grid:** Breathing rate rises smoothly from ~22 breaths/min at rest to ~62 breaths/min at max power with $\pm 10\%$ timing jitter.

### Smooth, Non-Robotic Clean Physiological Curves
Avoid flat-topped square staircases! Use realistic multi-channel kinetics and a high-intensity slow component:
1. **$\dot{V}O_2(t)$ (L/min):**
   - Rest target: `0.62` L/min.
   - Exercise steady-state base: $\dot{V}O_{2,\text{base}}(P) = 0.70 + 0.0096 \cdot P$ (gives ~1.76 at 110 W, ~3.00 at 240 W, ~3.87 at 330 W, ~4.92 before gentle ceiling).
   - Apply realistic Phase II first-order kinetics ($\tau_{O2} \approx 35$ s, configurable) PLUS a **slow component** for steps above `vt1_true_w` (gradual continuous upward drift across each step, strengthening above `vt2_true_w`, while staying bounded below realistic max ~4.7–5.0 L/min).
2. **$\dot{V}CO_2(t)$ (L/min) — V-Slope & Buffering:**
   - Slightly slower kinetics ($\tau_{CO2} \approx 45$ s) on the aerobic metabolic component so transient step-to-step dynamics look organic.
   - Parameterized directly against aerobic $\dot{V}O_2$ with **Transition Sharpness $\kappa \in [0, 1]$** controlling softplus width $s(\kappa)$:
     - Below `vt1_true_w`: aerobic slope $S_1 \approx 0.90$ with configurable `baseline_rer` (default `0.86`, slider `0.78–0.94`, allowing both fat-burning and high-RER carb-fed athletes like the attached PDF) so RER rises gently toward ~0.92–0.94 at VT1 and true Fat oxidation forms a clean bell curve peaking around ~190–220 W.
     - Above `vt1_true_w`: bicarbonate buffering increases the V-Slope to $S_2 \approx 1.32$ via softplus at $\dot{V}O_{2,\text{VT1}}$, crossing $\text{RER} = 1.00$ right around `vt2_true_w`.
     - Above `vt2_true_w`: additional non-metabolic $CO_2$ blow-off raises $\dot{V}CO_2$ steeply to ~5.6–5.9 L/min at 440 W ($\text{RER} \approx 1.20\text{–}1.25$), matching Page 13!
3. **$\dot{V}E(t)$ (L/min) — Respiratory Compensation (Page 15):**
   - Base linear coupling below VT2 with anatomical dead-space intercept:
     $$\dot{V}E_{\text{base}} = 9.5 + 23.5 \cdot \dot{V}CO_2$$
     (At rest $\dot{V}CO_2 \approx 0.55 \Rightarrow \dot{V}E \approx 22.4$ L/min, naturally producing $\dot{V}E/\dot{V}O_2 \approx 34$ and $\dot{V}E/\dot{V}CO_2 \approx 39$ at rest, falling smoothly to a nadir of ~23–25 around VT1!)
   - Above $\dot{V}CO_{2,\text{VT2}}$ (~3.9 L/min): steep softplus upturn with $\Delta m_{VE} \approx +36$ (total slope jumping from ~23.5 to ~60 L/L), driving $\dot{V}E$ from ~105 L/min at VT2 up to ~195–205 L/min at 440 W (matching Page 15's sharp upward bend!).
   - Apply realistic ventilatory kinetics ($\tau_{VE} \approx 50$ s).
4. **$PetO_2(t)$ & $PetCO_2(t)$ (mmHg) — Coupled via Alveolar Gas Equation:**
   - Physiological dead-space fraction $V_D/V_T$ decreases smoothly with tidal volume from ~0.34 at rest to ~0.18 at moderate/high exercise.
   - Effective alveolar ventilation: $\dot{V}_A = \dot{V}E \cdot (1 - V_D/V_T)$.
   - Compute directly from the simulated (noisy!) gases:
     $$PetCO_2 = \frac{863 \cdot \dot{V}CO_2}{\dot{V}_A}, \qquad PetO_2 = P_I O_2 - \frac{863 \cdot \dot{V}O_2}{\dot{V}_A}$$
     (Use $P_I O_2 = 143$ mmHg, matching ambient ~950 mBar; add small alveolar mixing jitter $\pm 0.8$ mmHg).
   - Verify clean physiology:
     - $PetCO_2$: ~34–36 mmHg at rest → rises to ~41–43 mmHg plateau between VT1 and VT2 → drops sharply to ~31–33 mmHg above VT2.
     - $PetO_2$: ~106–109 mmHg at rest → drops to nadir ~92–94 mmHg at VT1 → rises gently in the isocapnic zone → climbs sharply to ~112–115 mmHg above VT2.

### Calibrated, Physiologically Realistic Non-Periodic Disturbances
Fix the unphysical signal collapses from v1 by separating **shared ventilatory fluctuations** from **independent gas-channel noise**:
1. **Shared Ventilatory Jitter (`sigma_vent_pct`, default `6%`):** Breath-to-breath tidal/rate scatter applied simultaneously to $\dot{V}E$, $\dot{V}O_2$, and $\dot{V}CO_2$ (with slight phase/ratio imperfection).
2. **Independent Gas-Analyzer Noise (`sigma_gas_pct`, default `2.5%`):** Independent multiplicative noise on $\dot{V}O_2$ and $\dot{V}CO_2$ (drives realistic jaggedness in $\dot{V}E/\dot{V}O_2$, $ExCO_2$, and Fat oxidation without making $\dot{V}O_2$ collapse).
3. **Erratic Non-Periodic Breathing Drift (`drift_vent_pct`, default `3.0%`; `drift_gas_pct`, default `1.0%`):**
   - Orn
