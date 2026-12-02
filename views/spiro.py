"""Page 3 — Spiroergometry Step-Test Uncertainty Explorer (Module 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.plotting_spiro import (
    plot_spiro_clean_mpl,
    plot_spiro_clean_plotly,
    plot_spiro_disturbances_mpl,
    plot_spiro_disturbances_plotly,
    plot_spiro_fatmax_bias_mpl,
    plot_spiro_fatmax_mc_plotly,
    plot_spiro_fatmax_mpl,
    plot_spiro_fatmax_plotly,
    plot_spiro_smoothing_lab_mpl,
    plot_spiro_smoothing_lab_plotly,
    plot_spiro_vt1_report_mpl,
    plot_spiro_vt1_report_plotly,
    plot_spiro_vt2_report_mpl,
    plot_spiro_vt2_report_plotly,
    plot_spiro_vt_mc_mpl,
    plot_spiro_vt_mc_plotly,
)
from core.spiro_generator import (
    SPIRO_NOISE_PRESETS,
    SpiroAthleteProfile,
    SpiroNoiseModel,
    SpiroStepProtocol,
    simulate_spiro_test,
)
from core.spiro_smoothing import (
    SMOOTHING_METHOD_LABELS,
    SmoothingMethod,
    apply_spiro_smoothing,
)
from core.spiro_thresholds import (
    FATMAX_METHOD_LABELS,
    compare_smoothing_windows_on_thresholds,
    default_vt1_fit_window,
    default_vt2_fit_window,
    detect_fatmax_all,
    detect_vt1_vslope,
    detect_vt2_ve_vco2,
    monte_carlo_spiro,
)
from views._ui import render_export_buttons, render_page_header


@st.cache_data(show_spinner=False)
def _cached_spiro_mc(
    proto_dict: dict,
    ath_dict: dict,
    noise_dict: dict,
    smoothing_method: str,
    window_s: float,
    poly_order: int,
    n_sim: int,
    seed: int,
):
    return monte_carlo_spiro(
        protocol=SpiroStepProtocol(**proto_dict),
        athlete=SpiroAthleteProfile(**ath_dict),
        noise=SpiroNoiseModel(**noise_dict),
        smoothing_method=smoothing_method,  # type: ignore[arg-type]
        window_s=window_s,
        poly_order=poly_order,
        n_sim=n_sim,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

if "spiro_seed" not in st.session_state:
    st.session_state["spiro_seed"] = 42

st.sidebar.header("Spiroergometry Controls")

with st.sidebar.expander("Pure Step-Test Protocol", expanded=False):
    start_power_w = st.slider("Start Power (W)", 80, 160, 110, 10, key="sp_start_p")
    step_increment_w = st.select_slider("Step Increment (W)", options=[20, 30, 40], value=30, key="sp_inc")
    step_duration_s = st.select_slider("Step Duration (s)", options=[60, 180, 300], value=180, key="sp_dur")
    max_power_w = st.slider("Max Power (W)", 350, 480, 440, 10, key="sp_max_p")
    rest_baseline_s = st.select_slider("0 W Resting Baseline (s)", options=[0, 30, 60], value=60, key="sp_rest")

protocol = SpiroStepProtocol(
    start_power_w=float(start_power_w),
    step_increment_w=float(step_increment_w),
    step_duration_s=float(step_duration_s),
    max_power_w=float(max_power_w),
    rest_baseline_s=float(rest_baseline_s),
)

with st.sidebar.expander("Underlying CPET Physiology", expanded=True):
    vt1_true_w = st.slider("True VT1 (W)", 160, 300, 240, 5, key="sp_vt1")
    vt2_true_w = st.slider("True VT2 (W)", max(vt1_true_w + 40, 240), 390, max(330, vt1_true_w + 60), 5, key="sp_vt2")
    sharpness = st.slider(
        "Transition Sharpness κ",
        min_value=0.0,
        max_value=1.0,
        value=0.35,
        step=0.05,
        help="0.0 = smooth realistic physiological curve; 1.0 = razor-sharp textbook corner.",
        key="sp_sharp",
    )
    baseline_rer = st.slider(
        "Baseline RER (at low power)",
        min_value=0.78,
        max_value=0.94,
        value=0.86,
        step=0.01,
        help="Lower values reflect strong fat oxidation; higher values (~0.92+) mimic carb-fed athletes.",
        key="sp_rer",
    )
    tau_kin_s = st.slider(
        "VO₂ On-Kinetics τ_O2 (s)",
        min_value=0,
        max_value=50,
        value=35,
        step=5,
        help="Multi-channel kinetics scale proportionally (τ_CO2 ≈ 1.3× τ_O2, τ_VE ≈ 1.4× τ_O2). 0 s = instant steady state.",
        key="sp_tau",
    )

athlete = SpiroAthleteProfile(
    vt1_true_w=float(vt1_true_w),
    vt2_true_w=float(vt2_true_w),
    baseline_rer=float(baseline_rer),
    sharpness=float(sharpness),
    tau_kin_s=float(tau_kin_s),
)

noise_preset = st.sidebar.selectbox(
    "Disturbance Preset",
    options=list(SPIRO_NOISE_PRESETS.keys()),
    index=1,
    key="sp_noise_preset",
)
base_nm = SPIRO_NOISE_PRESETS[noise_preset]

with st.sidebar.expander("Erratic Disturbances & Sensor Bias", expanded=False):
    sigma_bbb_shared = st.slider("Shared Ventilatory Jitter (%)", 0.0, 12.0, float(base_nm.sigma_bbb_shared * 100.0), 0.5, key="sp_bbb_s")
    sigma_bbb_gas = st.slider("Independent O₂/CO₂ Noise (%)", 0.0, 6.0, float(base_nm.sigma_bbb_gas * 100.0), 0.5, key="sp_bbb_g")
    drift_amp = st.slider("Ventilatory OU Drift & Sighs (%)", 0.0, 10.0, float(base_nm.drift_amp * 100.0), 0.5, key="sp_drift")
    drift_gas_amp = st.slider("Independent Gas-Ratio Drift (%)", 0.0, 3.0, float(base_nm.drift_gas_amp * 100.0), 0.2, key="sp_drift_g")
    leak_rate = st.slider("Sporadic Mask Leakage (events/min)", 0.0, 0.40, float(base_nm.leak_rate_per_min), 0.02, key="sp_leak")
    co2_bias_pct = st.slider("Systematic CO₂ Sensor Bias (%)", -4.0, 4.0, float(base_nm.co2_bias_pct), 0.25, key="sp_bias")
    channel_lag_s = st.slider("O₂/CO₂ Channel Lag Mismatch (s)", 0.0, 4.0, float(base_nm.channel_lag_s), 0.25, key="sp_lag")

noise = SpiroNoiseModel(
    sigma_bbb_shared=sigma_bbb_shared / 100.0,
    sigma_bbb_gas=sigma_bbb_gas / 100.0,
    drift_amp=drift_amp / 100.0,
    drift_gas_amp=drift_gas_amp / 100.0,
    leak_rate_per_min=float(leak_rate),
    co2_bias_pct=float(co2_bias_pct),
    channel_lag_s=float(channel_lag_s),
    sigma_pet_mmhg=base_nm.sigma_pet_mmhg,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Active Smoothing Setting")
method_options = list(SMOOTHING_METHOD_LABELS.keys())
active_method: SmoothingMethod = st.sidebar.selectbox(
    "Smoothing Method",
    options=method_options,
    format_func=lambda m: SMOOTHING_METHOD_LABELS[m],  # type: ignore[index]
    index=1,  # Trailing MA (standard lab default)
    key="sp_smooth_method",
)
active_window_s = float(
    st.sidebar.slider("Smoothing Window Width (s)", 5, 60, 30, 5, key="sp_smooth_win")
)
savgol_order = 2

st.sidebar.markdown("---")
c_s, c_b = st.sidebar.columns([1.1, 1.1])
seed_val = int(
    c_s.number_input("Seed", min_value=0, max_value=999_999, value=int(st.session_state["spiro_seed"]), step=1, key="sp_seed_in")
)
st.session_state["spiro_seed"] = seed_val
if c_b.button("Re-run Same Athlete", width="stretch", key="sp_rerun_sidebar"):
    st.session_state["spiro_seed"] = int(st.session_state["spiro_seed"]) + 1
    st.rerun()

# Simulate active test once
data = simulate_spiro_test(protocol=protocol, athlete=athlete, noise=noise, seed=int(st.session_state["spiro_seed"]))
smoothed = apply_spiro_smoothing(data, method=active_method, window_s=active_window_s, poly_order=savgol_order)

proto_dict = {
    "start_power_w": protocol.start_power_w,
    "step_increment_w": protocol.step_increment_w,
    "step_duration_s": protocol.step_duration_s,
    "max_power_w": protocol.max_power_w,
    "rest_baseline_s": protocol.rest_baseline_s,
}
ath_dict = {
    "vt1_true_w": athlete.vt1_true_w,
    "vt2_true_w": athlete.vt2_true_w,
    "baseline_rer": athlete.baseline_rer,
    "sharpness": athlete.sharpness,
    "tau_kin_s": athlete.tau_kin_s,
}
noise_dict = {
    "sigma_bbb_shared": noise.sigma_bbb_shared,
    "sigma_bbb_gas": noise.sigma_bbb_gas,
    "drift_amp": noise.drift_amp,
    "drift_gas_amp": noise.drift_gas_amp,
    "leak_rate_per_min": noise.leak_rate_per_min,
    "co2_bias_pct": noise.co2_bias_pct,
    "channel_lag_s": noise.channel_lag_s,
    "sigma_pet_mmhg": noise.sigma_pet_mmhg,
}

# ---------------------------------------------------------------------------
# Header & Physiological Reference Guide (VE, VO2, VCO2, PetO2 & PetCO2)
# ---------------------------------------------------------------------------

render_page_header(
    module_badge="MODULE 2 — SPIROERGOMETRY STEP TESTING",
    title="Spiroergometry Step-Test Uncertainty Explorer",
    subtitle=(
        "Cortex MetaMax-style CPET diagnostics showing why extracting **VT1**, **VT2**, and **FATmax** from a pure "
        "cycling step test suffers from non-periodic drift, smoothing-induced false confidence, fit-window sensitivity, "
        "and stoichiometric fragility."
    ),
)

with st.expander("Physiological Signal Reference Guide (VE, VO₂, VCO₂, PetO₂ / PetCO₂ & Derived Signals)", expanded=True):
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.markdown(
            """
            <div class="gas-card" style="border-top: 3px solid #15803D;">
            <b>VE — Minute Ventilation (L/min)</b><br>
            <span style="font-size:0.88rem; color:#334155;">
            Total air breathed per minute. Scales linearly with VCO₂ below VT2 (~24 L air per L CO₂), then accelerates
            steeply above <b>VT2</b> (~60 L/L, climbing to ~200 L/min) during respiratory compensation.
            </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """
            <div class="gas-card" style="border-top: 3px solid #1E3A5F;">
            <b>VO₂ — Oxygen Uptake (L/min)</b><br>
            <span style="font-size:0.88rem; color:#334155;">
            Oxygen consumed per minute for aerobic ATP production. Scales nearly linearly with cycling power via
            Phase II kinetics (τ ≈ 35 s), plus a gradual upward slow component above VT1.
            </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            """
            <div class="gas-card" style="border-top: 3px solid #B91C1C;">
            <b>VCO₂ — Carbon Dioxide Output (L/min)</b><br>
            <span style="font-size:0.88rem; color:#334155;">
            CO₂ exhaled from aerobic fuel oxidation plus extra non-metabolic CO₂ released when bicarbonate buffers
            rising H⁺ above <b>VT1</b>, driving RER above 1.00 near VT2.
            </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g4:
        st.markdown(
            """
            <div class="gas-card" style="border-top: 3px solid #B45309;">
            <b>PetO₂ &amp; PetCO₂ (mmHg)</b><br>
            <span style="font-size:0.88rem; color:#334155;">
            End-tidal partial pressures reflecting alveolar gas exchange. At <b>VT1</b>, PetO₂ hits its nadir and rises
            while PetCO₂ stays flat (isocapnic buffering). At <b>VT2</b>, hyperventilation drives a sharp drop in PetCO₂.
            </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(
        "**Derived diagnostic signals:** **V-Slope** (VCO₂ vs. VO₂ → VT1), **Ventilatory Equivalents** "
        "(VE/VO₂ & VE/VCO₂), **Excess CO₂** (ExCO₂ = VCO₂·[RER − 1]), **RER** (VCO₂/VO₂), and "
        "**Fat / CHO Oxidation** (Jeukendrup & Wallis stoichiometry)."
    )

# ---------------------------------------------------------------------------
# 5-Stage Progressive Flow
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Stage 1: Clean Physiology",
        "Stage 2: Erratic Disturbances",
        "Stage 3: Smoothing Window Lab",
        "Stage 4: MetaMax VT1 & VT2 Reports",
        "Stage 5: The FATmax Illusion",
    ]
)

# ---------------------------------------------------------------------------
# STAGE 1: Clean 3-Gas Physiology & Transition Sharpness
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Stage 1: Clean Multi-Channel Physiology (Rest Baseline + Organic Kinetics)")
    st.markdown(
        "A 60 s resting baseline (0 W) feeds into 3-minute cycling steps with multi-channel kinetics "
        f"($\\tau_{{O2}} = {athlete.tau_o2_eff:.0f}$ s, $\\tau_{{CO2}} = {athlete.tau_co2_eff:.0f}$ s, "
        f"$\\tau_{{VE}} = {athlete.tau_ve_eff:.0f}$ s) and a high-intensity slow component—eliminating artificial "
        "flat staircases even before noise enters."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True VT1", f"{athlete.vt1_true_w:.0f} W", f"VO₂ = {athlete.vo2_ss(athlete.vt1_true_w):.2f} L/min")
    m2.metric("True VT2", f"{athlete.vt2_true_w:.0f} W", f"VE = {athlete.ve_ss(athlete.vt2_true_w):.0f} → {data.ve_true[-1]:.0f} L/min")
    m3.metric("True FATmax", f"{data.fatmax_true_w:.0f} W", f"{data.fatmax_true_g_h:.1f} g/h")
    m4.metric("Transition Sharpness κ", f"{athlete.sharpness:.2f}", f"Softplus s = {athlete.smoothness:.2f} L/min")

    st.plotly_chart(plot_spiro_clean_plotly(data), width="stretch")

    render_export_buttons(
        lambda: plot_spiro_clean_mpl(data),
        stem="fig_spiro_clean_physiology",
        key_prefix="exp_sp_s1",
    )

# ---------------------------------------------------------------------------
# STAGE 2: Erratic Non-Periodic Disturbances
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Stage 2: Calibrated Non-Periodic Disturbances (Shared Jitter, Gas Noise & Bounded Drift)")
    st.markdown(
        "Real CPET corruption separates **shared breath-depth jitter** (hitting VE, VO₂, and VCO₂ together) from "
        "smaller **independent O₂/CO₂ analyzer noise**, layered with soft-clipped non-periodic Ornstein–Uhlenbeck "
        "ventilatory drift and light sporadic mask leaks."
    )

    c1, c2, c3 = st.columns([1.1, 1.1, 1.0])
    show_true_s2 = c1.checkbox("Show Clean True Physiology Underneath", value=True, key="sp_s2_true")
    show_leaks_s2 = c2.checkbox("Highlight Sporadic Mask Leaks", value=True, key="sp_s2_leaks")
    if c3.button("Re-run Same Athlete", width="stretch", key="sp_s2_rerun"):
        st.session_state["spiro_seed"] = int(st.session_state["spiro_seed"]) + 1
        st.rerun()

    st.plotly_chart(
        plot_spiro_disturbances_plotly(data, show_true=show_true_s2, show_leaks=show_leaks_s2),
        width="stretch",
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Breaths Recorded", f"{data.time_s.size}")
    k2.metric("Mask-Leak Breaths", f"{int(np.sum(data.leak_mask))}", f"{100.0 * np.mean(data.leak_mask):.1f}% of test")
    k3.metric("CO₂ Calibration Bias", f"{noise.co2_bias_pct:+.1f}%")
    k4.metric("Channel Lag Mismatch", f"{noise.channel_lag_s:.1f} s")

    render_export_buttons(
        lambda: plot_spiro_disturbances_mpl(data, show_true=show_true_s2),
        stem="fig_spiro_erratic_disturbances",
        key_prefix="exp_sp_s2",
    )

# ---------------------------------------------------------------------------
# STAGE 3: Dedicated Smoothing Window Lab
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Stage 3: Dedicated Smoothing Window Lab (Lag, Autocorrelation & Surviving Drift)")
    st.markdown(
        "Lab software hides breath-by-breath chaos behind a **30 s trailing moving average**. That creates two hidden "
        "traps: (1) a **phase lag** shifting rising steps rightward, and (2) massive **autocorrelation** collapsing "
        "effective sample size ($N_{\\text{eff}} \\ll N$), while slow non-periodic drifts sail right through!"
    )

    c1, c2, c3 = st.columns([1.0, 1.6, 1.0])
    sig_choice = c1.selectbox(
        "Signal to Inspect",
        options=["vo2", "vco2", "ve", "peto2", "petco2", "fat"],
        format_func=lambda k: {
            "vo2": "VO₂ (L/min)",
            "vco2": "VCO₂ (L/min)",
            "ve": "VE (L/min)",
            "peto2": "PetO₂ (mmHg)",
            "petco2": "PetCO₂ (mmHg)",
            "fat": "Fat Oxidation (g/h)",
        }[k],
        key="sp_s3_sig",
    )
    overlay_presets = {
        "10 s Trailing MA": ("trailing_ma", 10.0),
        "20 s Trailing MA": ("trailing_ma", 20.0),
        "30 s Trailing MA (Lab Default)": ("trailing_ma", 30.0),
        "45 s Trailing MA": ("trailing_ma", 45.0),
        "30 s Centered MA": ("centered_ma", 30.0),
        "30 s Savitzky–Golay": ("savgol", 30.0),
    }
    chosen_overlays = c2.multiselect(
        "Compare Smoothing Settings (up to 4)",
        options=list(overlay_presets.keys()),
        default=["10 s Trailing MA", "30 s Trailing MA (Lab Default)", "30 s Centered MA"],
        max_selections=4,
        key="sp_s3_overlays",
    )
    show_raw_s3 = c3.checkbox("Show Raw Breaths", value=True, key="sp_s3_raw")

    overlays_sm = [
        apply_spiro_smoothing(data, method=overlay_presets[name][0], window_s=overlay_presets[name][1])  # type: ignore[arg-type]
        for name in (chosen_overlays or ["30 s Trailing MA (Lab Default)"])
    ]

    st.plotly_chart(
        plot_spiro_smoothing_lab_plotly(data, overlays_sm, signal_key=sig_choice, show_raw=show_raw_s3, show_true=True),
        width="stretch",
    )

    d = smoothed.diagnostics
    st.markdown(f"#### Active Setting Diagnostics: **{d.label}**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Induced Time Lag", f"{d.lag_s:.1f} s", f"≈ {d.power_shift_w:+.1f} W shift")
    m2.metric("Lag-1 Autocorrelation (ρ₁)", f"{d.rho1:.3f}")
    m3.metric("Effective N_eff vs. Naive N", f"{d.n_eff:.0f} / {d.n_raw}", f"{100.0 * d.n_eff / d.n_raw:.1f}% independent")
    m4.metric("Naive CI Under-Reporting", f"{d.inflation_factor:.1f}×", "too narrow if treated as i.i.d.")

    diag_rows = [
        {
            "Smoothing Setting": sm.diagnostics.label,
            "Time Lag (s)": round(sm.diagnostics.lag_s, 1),
            "Power Shift (W)": round(sm.diagnostics.power_shift_w, 1),
            "Lag-1 ρ₁": round(sm.diagnostics.rho1, 3),
            "Naive N": sm.diagnostics.n_raw,
            "Effective N_eff": round(sm.diagnostics.n_eff, 1),
            "Naive CI Shrinkage": f"{sm.diagnostics.inflation_factor:.1f}×",
        }
        for sm in overlays_sm
    ]
    st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)

    render_export_buttons(
        lambda: plot_spiro_smoothing_lab_mpl(data, overlays_sm, signal_key=sig_choice),
        stem="fig_spiro_smoothing_lab",
        key_prefix="exp_sp_s3",
    )

# ---------------------------------------------------------------------------
# STAGE 4: MetaMax VT1 & VT2 Report Views + Interactive Fit Windows + CIs
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Stage 4: MetaMax-Style VT1 & VT2 Reports — Fit-Window Sensitivity & The Smoothing CI Trap")
    st.markdown(
        "Drag the **fit-window boundaries** below (grey excluded vs. red/dark-red active points) just like an analyst "
        "in Cortex MetaSoft. Compare the **Naive 95% CI** (treating all smoothed points as independent) against the "
        "honest **Autocorrelation-Adjusted 95% CI ($N_{\\text{eff}}$)**."
    )

    c_view, c_true = st.columns([2.2, 1.0])
    report_view = c_view.radio(
        "Diagnostic Report Layout",
        options=["VT1 Report View (MetaMax Page 13/14)", "VT2 Report View (MetaMax Page 15)"],
        horizontal=True,
        key="sp_s4_view",
    )
    show_true_s4 = c_true.checkbox("Show Known True Thresholds", value=True, key="sp_s4_true")

    # Compute default fit windows from current smoothed test
    active_ex = smoothed.step_idx >= 0
    vo2_ex_min = round(float(np.min(smoothed.vo2[active_ex])), 2)
    vo2_ex_max = round(float(np.max(smoothed.vo2[active_ex])), 2)
    def_vt1_lo, def_vt1_hi = default_vt1_fit_window(smoothed)
    def_vt1_lo = float(np.clip(def_vt1_lo, vo2_ex_min, max(vo2_ex_min + 0.1, vo2_ex_max - 0.5)))
    def_vt1_hi = float(np.clip(def_vt1_hi, min(vo2_ex_max, def_vt1_lo + 0.4), vo2_ex_max))

    vc_ex_min = round(float(np.min(smoothed.vco2[active_ex])), 2)
    vc_ex_max = round(float(np.max(smoothed.vco2[active_ex])), 2)

    # Interactive VT1 & VT2 fit-window sliders
    w_col1, w_col2 = st.columns(2)
    with w_col1:
        vt1_win = st.slider(
            "VT1 V-Slope Fit Window — Active VO₂ Range (L/min)",
            min_value=float(vo2_ex_min),
            max_value=float(vo2_ex_max),
            value=(def_vt1_lo, def_vt1_hi),
            step=0.05,
            help="Grey points lie outside this range; red/dark-red points drive the 2-line V-Slope fit.",
            key="sp_s4_vt1_win",
        )
    vt1 = detect_vt1_vslope(smoothed, vo2_min=vt1_win[0], vo2_max=vt1_win[1])

    def_vt2_lo, def_vt2_hi = default_vt2_fit_window(smoothed, vt1_result=vt1)
    def_vt2_lo = float(np.clip(def_vt2_lo, vc_ex_min, max(vc_ex_min + 0.1, vc_ex_max - 0.5)))
    def_vt2_hi = float(np.clip(def_vt2_hi, min(vc_ex_max, def_vt2_lo + 0.4), vc_ex_max))
    with w_col2:
        vt2_win = st.slider(
            "VT2 VE–VCO₂ Fit Window — Active VCO₂ Range (L/min)",
            min_value=float(vc_ex_min),
            max_value=float(vc_ex_max),
            value=(def_vt2_lo, def_vt2_hi),
            step=0.05,
            help="Grey points lie outside this range; red/dark-red points drive the 2-line VE vs. VCO₂ fit.",
            key="sp_s4_vt2_win",
        )
    vt2 = detect_vt2_ve_vco2(smoothed, vt1_result=vt1, vco2_min=vt2_win[0], vco2_max=vt2_win[1])

    # Active report view cards + MetaMax plot + export
    if report_view.startswith("VT1"):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Detected VT1 (V-Slope)",
            f"{vt1.power_w:.0f} W" if vt1.valid else vt1.status,
            f"{vt1.power_w - athlete.vt1_true_w:+.0f} W vs True {athlete.vt1_true_w:.0f} W" if vt1.valid else None,
        )
        k2.metric(
            "Naive 95% CI (False i.i.d.)",
            f"±{0.5 * vt1.ci_naive_width_w:.1f} W" if vt1.valid else "N/A",
            f"[{vt1.ci_naive_w_low:.0f}, {vt1.ci_naive_w_high:.0f}] W (N={vt1.n_fit})" if vt1.valid else None,
        )
        k3.metric(
            "Adjusted 95% CI (N_eff)",
            f"±{0.5 * vt1.ci_adj_width_w:.1f} W" if vt1.valid else "N/A",
            f"[{vt1.ci_adj_w_low:.0f}, {vt1.ci_adj_w_high:.0f}] W ({vt1.ci_inflation_ratio:.1f}× wider)" if vt1.valid else None,
        )
        k4.metric(
            "V-Slope S1 → S2",
            f"{vt1.slope1:.2f} → {vt1.slope2:.2f}" if vt1.valid else "N/A",
            f"Active {vt1.n_fit} / {smoothed.time_s.size} breaths",
        )

        st.plotly_chart(
            plot_spiro_vt1_report_plotly(data, smoothed, vt1, show_true=show_true_s4),
            width="stretch",
        )
        render_export_buttons(
            lambda: plot_spiro_vt1_report_mpl(data, smoothed, vt1, show_true=show_true_s4),
            stem="fig_spiro_vt1_report",
            key_prefix="exp_sp_s4_vt1",
        )
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Detected VT2 (VE vs. VCO₂)",
            f"{vt2.power_w:.0f} W" if vt2.valid else vt2.status,
            f"{vt2.power_w - athlete.vt2_true_w:+.0f} W vs True {athlete.vt2_true_w:.0f} W" if vt2.valid else None,
        )
        k2.metric(
            "Naive 95% CI (False i.i.d.)",
            f"±{0.5 * vt2.ci_naive_width_w:.1f} W" if vt2.valid else "N/A",
            f"[{vt2.ci_naive_w_low:.0f}, {vt2.ci_naive_w_high:.0f}] W (N={vt2.n_fit})" if vt2.valid else None,
        )
        k3.metric(
            "Adjusted 95% CI (N_eff)",
            f"±{0.5 * vt2.ci_adj_width_w:.1f} W" if vt2.valid else "N/A",
            f"[{vt2.ci_adj_w_low:.0f}, {vt2.ci_adj_w_high:.0f}] W ({vt2.ci_inflation_ratio:.1f}× wider)" if vt2.valid else None,
        )
        k4.metric(
            "VE/VCO₂ Slope S1 → S2",
            f"{vt2.slope1:.1f} → {vt2.slope2:.1f} L/L" if vt2.valid else "N/A",
            f"Active {vt2.n_fit} / {smoothed.time_s.size} breaths",
        )

        st.plotly_chart(
            plot_spiro_vt2_report_plotly(data, smoothed, vt2, show_true=show_true_s4),
            width="stretch",
        )
        render_export_buttons(
            lambda: plot_spiro_vt2_report_mpl(data, smoothed, vt2, show_true=show_true_s4),
            stem="fig_spiro_vt2_report",
            key_prefix="exp_sp_s4_vt2",
        )

    if st.checkbox("Show False-Confidence Smoothing Trap Table (Naive vs. Adjusted CI across windows)", value=True, key="sp_s4_cmp_win"):
        win_df = pd.DataFrame(compare_smoothing_windows_on_thresholds(data))
        st.dataframe(win_df, width="stretch", hide_index=True)

    st.markdown("#### Monte Carlo Repeatability: Same Athlete Re-Tested Independently")
    mc_n_spiro = st.slider("Monte Carlo Simulated Tests (n_sim)", 50, 500, 200, 50, key="sp_mc_nsim")
    with st.spinner("Running Spiroergometry Monte Carlo..."):
        mc_spiro = _cached_spiro_mc(
            proto_dict=proto_dict,
            ath_dict=ath_dict,
            noise_dict=noise_dict,
            smoothing_method=active_method,
            window_s=active_window_s,
            poly_order=3,
            n_sim=mc_n_spiro,
            seed=int(st.session_state["spiro_seed"]),
        )

    st.plotly_chart(plot_spiro_vt_mc_plotly(mc_spiro), width="stretch")

    vt_mc_df = pd.DataFrame(
        [
            {
                "Threshold": st_m.label,
                "True (W)": round(st_m.true_w, 1),
                "MC Mean (W)": round(st_m.mean_w, 1) if st_m.n_valid else np.nan,
                "Bias (W)": round(st_m.bias_w, 1) if st_m.n_valid else np.nan,
                "SD (W)": round(st_m.sd_w, 1) if st_m.n_valid else np.nan,
                "95% Range (W)": f"[{st_m.ci_95_low:.0f}, {st_m.ci_95_high:.0f}]" if st_m.n_valid else "—",
                "95% Width (W)": round(st_m.width_95_w, 1) if st_m.n_valid else np.nan,
                "Failure Rate": f"{100.0 * st_m.failure_rate:.1f}%",
            }
            for st_m in (mc_spiro.vt1, mc_spiro.vt2)
        ]
    )
    st.dataframe(vt_mc_df, width="stretch", hide_index=True)

    render_export_buttons(
        lambda: plot_spiro_vt_mc_mpl(mc_spiro),
        stem="fig_spiro_vt_monte_carlo",
        key_prefix="exp_sp_s4_mc",
    )

# ---------------------------------------------------------------------------
# STAGE 5: The FATmax Illusion (Curve-Method Comparison — MetaMax Page 17)
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("Stage 5: The FATmax Illusion — Curve-Method Disagreement & Calibration Fragility")
    st.markdown(
        "Stoichiometric fat oxidation $\\text{Fat} = 60(1.695\\,\\dot{V}O_2 - 1.701\\,\\dot{V}CO_2)$ is the **small "
        "difference of two large noisy numbers** (dropping cleanly to 0 g/h above VT2). Different curve-fitting "
        "conventions disagree widely on the same test, the $\\ge 90\\%$ Fatmax zone spans an enormous power range, "
        "and a tiny **±2% CO₂ sensor bias** wrecks the estimate."
    )

    c1, c2, c3, c4 = st.columns([1.4, 0.9, 0.9, 0.9])
    method_mode = c1.selectbox(
        "FATmax Curve Method Display",
        options=[
            "Overlay All Methods + ≥90% Zone",
            "Smoothed Curve Peak Only",
            "Step-End Average Only",
            "Polynomial Fit Only",
            "Fatmax Zone (≥90% Peak) Only",
        ],
        index=0,
        key="sp_s5_mode",
    )
    poly_order = c2.radio("Polynomial Order", options=[2, 3], index=1, horizontal=True, key="sp_s5_poly")
    show_true_fat = c3.checkbox("Show True Fat Curve", value=True, key="sp_s5_true")
    show_cho = c4.checkbox("Show CHO (g/h)", value=True, key="sp_s5_cho")

    mode_map = {
        "Overlay All Methods + ≥90% Zone": ("smoothed_peak", "step_end_avg", "poly_fit", "fatmax_zone"),
        "Smoothed Curve Peak Only": ("smoothed_peak",),
        "Step-End Average Only": ("step_end_avg",),
        "Polynomial Fit Only": ("poly_fit",),
        "Fatmax Zone (≥90% Peak) Only": ("fatmax_zone", "poly_fit"),
    }
    active_fm_methods = mode_map[method_mode]

    fatmax = detect_fatmax_all(data, smoothed, poly_order=int(poly_order))

    st.plotly_chart(
        plot_spiro_fatmax_plotly(
            data,
            smoothed,
            fatmax,
            active_methods=active_fm_methods,
            show_true=show_true_fat,
            show_cho=show_cho,
        ),
        width="stretch",
    )

    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("True FATmax", f"{data.fatmax_true_w:.0f} W", f"{data.fatmax_true_g_h:.1f} g/h")
    f2.metric("Smoothed Peak", f"{fatmax.smoothed_peak_w:.0f} W" if fatmax.valid_smoothed else "N/A", f"{fatmax.smoothed_peak_g_h:.1f} g/h")
    f3.metric("Step-End Average", f"{fatmax.step_end_peak_w:.0f} W" if fatmax.valid_step_end else "N/A", f"{fatmax.step_end_peak_g_h:.1f} g/h")
    f4.metric(f"Poly-{poly_order} Peak", f"{fatmax.poly_peak_w:.0f} W" if fatmax.valid_poly else "N/A", f"{fatmax.poly_peak_g_h:.1f} g/h")
    f5.metric(
        "≥90% Fatmax Zone Width",
        f"{fatmax.zone_width_w:.0f} W" if np.isfinite(fatmax.zone_width_w) else "N/A",
        f"[{fatmax.zone_low_w:.0f}, {fatmax.zone_high_w:.0f}] W" if np.isfinite(fatmax.zone_low_w) else None,
    )

    st.markdown("#### Live Calibration Fragility Demo: Impact of ±2% CO₂ Sensor Bias")
    bias_rows = []
    bias_objs = {}
    for b_pct in (-2.0, 0.0, +2.0):
        nm_b = SpiroNoiseModel(
            sigma_bbb_shared=noise.sigma_bbb_shared,
            sigma_bbb_gas=noise.sigma_bbb_gas,
            drift_amp=noise.drift_amp,
            drift_gas_amp=noise.drift_gas_amp,
            leak_rate_per_min=noise.leak_rate_per_min,
            co2_bias_pct=b_pct,
            channel_lag_s=noise.channel_lag_s,
            sigma_pet_mmhg=noise.sigma_pet_mmhg,
        )
        d_b = simulate_spiro_test(protocol, athlete, nm_b, seed=int(st.session_state["spiro_seed"]))
        sm_b = apply_spiro_smoothing(d_b, method=active_method, window_s=active_window_s)
        fm_b = detect_fatmax_all(d_b, sm_b, poly_order=int(poly_order))
        bias_objs[b_pct] = (d_b, sm_b, fm_b)
        bias_rows.append(
            {
                "CO₂ Calibration Offset": f"{b_pct:+.1f}%",
                "Smoothed Peak (W)": round(fm_b.smoothed_peak_w, 1) if fm_b.valid_smoothed else np.nan,
                "Step-End Peak (W)": round(fm_b.step_end_peak_w, 1) if fm_b.valid_step_end else np.nan,
                f"Poly-{poly_order} Peak (W)": round(fm_b.poly_peak_w, 1) if fm_b.valid_poly else np.nan,
                "Peak Fat Rate (g/h)": round(fm_b.poly_peak_g_h, 1) if fm_b.valid_poly else np.nan,
                "≥90% Zone Width (W)": round(fm_b.zone_width_w, 1) if np.isfinite(fm_b.zone_width_w) else np.nan,
            }
        )
    st.dataframe(pd.DataFrame(bias_rows), width="stretch", hide_index=True)

    st.markdown("#### Monte Carlo FATmax Spread Across Curve Methods")
    with st.spinner("Computing FATmax Monte Carlo comparison..."):
        mc_fm = _cached_spiro_mc(
            proto_dict=proto_dict,
            ath_dict=ath_dict,
            noise_dict=noise_dict,
            smoothing_method=active_method,
            window_s=active_window_s,
            poly_order=int(poly_order),
            n_sim=mc_n_spiro,
            seed=int(st.session_state["spiro_seed"]),
        )

    st.plotly_chart(plot_spiro_fatmax_mc_plotly(mc_fm), width="stretch")

    fm_mc_rows = []
    for m_key in ("smoothed_peak", "step_end_avg", "poly_fit"):
        st_m = mc_fm.fatmax[m_key]
        fm_mc_rows.append(
            {
                "FATmax Method": FATMAX_METHOD_LABELS[m_key],
                "True FATmax (W)": round(st_m.true_w, 1),
                "MC Mean (W)": round(st_m.mean_w, 1) if st_m.n_valid else np.nan,
                "Bias (W)": round(st_m.bias_w, 1) if st_m.n_valid else np.nan,
                "SD (W)": round(st_m.sd_w, 1) if st_m.n_valid else np.nan,
                "95% Range (W)": f"[{st_m.ci_95_low:.0f}, {st_m.ci_95_high:.0f}]" if st_m.n_valid else "—",
                "95% Width (W)": round(st_m.width_95_w, 1) if st_m.n_valid else np.nan,
                "Failure Rate": f"{100.0 * st_m.failure_rate:.1f}%",
            }
        )
    st.dataframe(pd.DataFrame(fm_mc_rows), width="stretch", hide_index=True)

    e1, e2 = st.columns(2)
    with e1:
        render_export_buttons(
            lambda: plot_spiro_fatmax_mpl(data, smoothed, fatmax, mc=mc_fm),
            stem="fig_spiro_fatmax_methods",
            key_prefix="exp_sp_s5a",
        )
    with e2:
        render_export_buttons(
            lambda: plot_spiro_fatmax_bias_mpl(
                bias_objs[-2.0][0], bias_objs[0.0][0], bias_objs[+2.0][0],
                bias_objs[-2.0][1], bias_objs[0.0][1], bias_objs[+2.0][1],
                bias_objs[-2.0][2], bias_objs[0.0][2], bias_objs[+2.0][2],
            ),
            stem="fig_spiro_fatmax_co2_bias",
            key_prefix="exp_sp_s5b",
        )
