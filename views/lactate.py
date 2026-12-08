"""Page 2 — Lactate Step Tests (Module 1 v2).

Strictly separates:
  - Part A: Pure Method & Statistical Uncertainty (static underlying curve + 3 physical
    device/sampling error controls on a Time + synced Power staircase axis)
  - Part B: Physiological Test-Related Uncertainty by Intensity Domain & Combined Monte Carlo
    (Zone 1 < LT1, Zone 2 LT1–MLSS, Zone 3 > MLSS + established Jorfeldt/Freund efflux lag,
    strictly excluding day-to-day biological variability)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.fitting import (
    CovMode,
    FitMethod,
    IntervalMode,
    find_best_split,
    fit_piecewise_ranges,
    run_lt2_monte_carlo,
)
from core.generator import (
    ATHLETE_PRESETS,
    LACTATE_METER_PRESETS,
    STEP_DURATION_PRESETS_S,
    AthleteProfile,
    NoiseModel,
    StepProtocol,
    simulate_step_test,
)
from core.lactate_physiology import (
    PhysiologyParams,
    run_combined_test_mc,
    simulate_physiological_step_test,
    simulate_zone_step_responses,
    sweep_step_durations,
)
from core.lt1 import LT1_METHOD_LABELS, detect_all_lt1, run_lt1_monte_carlo, true_lt1_references
from core.plotting import (
    plot_combined_test_mc_mpl,
    plot_combined_test_mc_plotly,
    plot_duration_curves_plotly,
    plot_interval_comparison_mpl,
    plot_lt1_combined_mpl,
    plot_lt1_mc_plotly,
    plot_lt1_time_plotly,
    plot_lt2_monte_carlo_mpl,
    plot_lt2_monte_carlo_plotly,
    plot_phys_step_test_plotly,
    plot_piecewise_time_mpl,
    plot_piecewise_time_plotly,
    plot_step_duration_shift_mpl,
    plot_step_duration_shift_plotly,
    plot_step_test_time_mpl,
    plot_step_test_time_plotly,
    plot_zone_kinetics_mpl,
    plot_zone_kinetics_plotly,
)
from views._ui import (
    render_export_buttons,
    render_methodological_disclaimer,
    render_page_header,
    render_references_expander,
)


# ---------------------------------------------------------------------------
# Cached Monte Carlo & Sweep Engines
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _cached_lt1_mc(
    athlete_dict: dict,
    protocol_dict: dict,
    noise_dict: dict,
    methods: tuple[str, ...],
    n_sim: int,
    seed: int,
    delta: float,
    fixed_level: float,
    step_rise: float,
):
    return run_lt1_monte_carlo(
        athlete=AthleteProfile(**athlete_dict),
        protocol=StepProtocol(**protocol_dict),
        noise=NoiseModel(**noise_dict),
        methods=methods,
        n_sim=n_sim,
        seed=seed,
        delta=delta,
        fixed_level=fixed_level,
        step_rise=step_rise,
    )


@st.cache_data(show_spinner=False)
def _cached_lt2_mc(
    athlete_dict: dict,
    protocol_dict: dict,
    noise_dict: dict,
    n_sim: int,
    seed: int,
    split_mode: str,
    line1_range: tuple[int, int] | None,
    line2_range: tuple[int, int] | None,
    method: str,
    cov_mode: str,
    interval_mode: str,
):
    return run_lt2_monte_carlo(
        athlete=AthleteProfile(**athlete_dict),
        protocol=StepProtocol(**protocol_dict),
        noise=NoiseModel(**noise_dict),
        n_sim=n_sim,
        seed=seed,
        split_mode=split_mode,  # type: ignore[arg-type]
        line1_range=line1_range,
        line2_range=line2_range,
        method=method,  # type: ignore[arg-type]
        cov_mode=cov_mode,  # type: ignore[arg-type]
        interval_mode=interval_mode,  # type: ignore[arg-type]
    )


@st.cache_data(show_spinner=False)
def _cached_duration_sweep(
    protocol_dict: dict,
    phys_dict: dict,
    noise_dict: dict,
    timing_offset_s: float,
    lt1_method: str,
    method: str,
):
    return sweep_step_durations(
        base_protocol=StepProtocol(**protocol_dict),
        phys=PhysiologyParams(**phys_dict),
        noise=NoiseModel(**noise_dict),
        timing_offset_s=timing_offset_s,
        lt1_method=lt1_method,
        method=method,  # type: ignore[arg-type]
    )


@st.cache_data(show_spinner=False)
def _cached_combined_mc(
    protocol_dict: dict,
    phys_dict: dict,
    noise_dict: dict,
    n_sim: int,
    split_mode: str,
    lt1_method: str,
    method: str,
    cov_mode: str,
    interval_mode: str,
    seed: int,
):
    return run_combined_test_mc(
        protocol=StepProtocol(**protocol_dict),
        phys=PhysiologyParams(**phys_dict),
        noise=NoiseModel(**noise_dict),
        n_sim=n_sim,
        split_mode=split_mode,  # type: ignore[arg-type]
        lt1_method=lt1_method,
        method=method,  # type: ignore[arg-type]
        cov_mode=cov_mode,  # type: ignore[arg-type]
        interval_mode=interval_mode,  # type: ignore[arg-type]
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Sidebar Controls — Global Protocol + 3 Physical Device/Sampling Errors ONLY
# ---------------------------------------------------------------------------

if "lac_seed" not in st.session_state:
    st.session_state["lac_seed"] = 42

st.sidebar.header("Step-Test Protocol (Time Axis)")

start_power_w = st.sidebar.slider("Start Power (W)", 60, 160, 110, 10, key="lac_start_pw")
step_increment_w = st.sidebar.select_slider(
    "Step Increment (W)",
    options=[20, 30, 40],
    value=30,
    key="lac_step_inc",
)
step_duration_s = st.sidebar.select_slider(
    "Step Duration",
    options=list(STEP_DURATION_PRESETS_S),
    value=180,
    format_func=lambda s: f"{s} s ({s // 60} min)",
    key="lac_step_dur_s",
)
max_power_w = st.sidebar.slider("Max Power (W)", 350, 500, 440, 10, key="lac_max_pw")

protocol = StepProtocol.from_power_range(
    start_power_w=float(start_power_w),
    max_power_w=float(max_power_w),
    step_increment_w=float(step_increment_w),
    step_duration_s=float(step_duration_s),
)

st.sidebar.markdown("---")
st.sidebar.header("Physical Device & Sampling Errors")
st.sidebar.caption("Strictly test-related error sources only (no day-to-day biological drift).")

meter_preset = st.sidebar.selectbox(
    "1. Lactate Meter (Bonaventura et al., 2015)",
    options=list(LACTATE_METER_PRESETS.keys()),
    index=0,
    key="lac_meter_preset",
)
if meter_preset == "Custom":
    lac_abs_sd = st.sidebar.slider("Meter Baseline SD (mmol/L)", 0.00, 0.40, 0.15, 0.01, key="lac_cust_sd")
    lac_rel_cv_pct = st.sidebar.slider("Meter Relative CV (%)", 0.0, 8.0, 3.5, 0.25, key="lac_cust_cv")
else:
    lac_abs_sd = LACTATE_METER_PRESETS[meter_preset]["lac_abs_sd"]
    lac_rel_cv_pct = LACTATE_METER_PRESETS[meter_preset]["lac_rel_cv"] * 100.0
    st.sidebar.caption(f"Meter spec: σ₀ = {lac_abs_sd:.2f} mmol/L, CV = {lac_rel_cv_pct:.1f}%")

erg_error_pct = st.sidebar.slider(
    "2. Ergometer Power Error (%)",
    min_value=0.0,
    max_value=4.0,
    value=2.0,
    step=0.25,
    help="Lode Excalibur Sport & Cyclus2 specification: ±2% above 100 W (±2 W below 100 W).",
    key="lac_erg_pct",
)
time_sd_s = st.sidebar.slider(
    "3. Time of Measurement Error σ_t (s)",
    min_value=0,
    max_value=20,
    value=5,
    step=1,
    help="Sampling timing jitter (seconds) relative to nominal end of each stage.",
    key="lac_time_sd",
)

noise = NoiseModel.from_device_spec(
    lac_abs_sd=float(lac_abs_sd),
    lac_rel_cv=float(lac_rel_cv_pct) / 100.0,
    ergometer_error_pct=float(erg_error_pct),
    time_sd_s=float(time_sd_s),
)

st.sidebar.markdown("---")
with st.sidebar.expander("Regression Engine Settings", expanded=False):
    fit_method_lbl = st.radio(
        "Regression Method",
        options=["ODR (Errors in Time/Power & Lactate)", "WLS (Lactate Error Only)"],
        index=0,
        key="lac_fit_method",
    )
    fit_method: FitMethod = "odr" if fit_method_lbl.startswith("ODR") else "wls"

    cov_mode_lbl = st.radio(
        "Covariance Scaling",
        options=["Lack-of-Fit Scaled: cov × max(1, res_var)", "Pure Measurement: cov"],
        index=0,
        key="lac_cov_mode",
    )
    cov_mode: CovMode = "lack_of_fit" if cov_mode_lbl.startswith("Lack-of-Fit") else "measurement"

    interval_lbl = st.radio(
        "Uncertainty Interval",
        options=["95% CI (Student-t / Welch–Satterthwaite)", "1σ (±1 SE)"],
        index=0,
        key="lac_interval_mode",
    )
    interval_mode: IntervalMode = "95ci" if interval_lbl.startswith("95%") else "1sigma"

col_seed, col_btn = st.sidebar.columns([1.15, 1.0])
seed_val = int(
    col_seed.number_input(
        "Random Seed",
        min_value=0,
        max_value=999_999,
        value=int(st.session_state["lac_seed"]),
        step=1,
        key="lac_seed_in",
    )
)
st.session_state["lac_seed"] = seed_val
if col_btn.button("Re-run Test", width="stretch", key="lac_new_draw"):
    st.session_state["lac_seed"] = int(st.session_state["lac_seed"]) + 1
    st.rerun()

# Base static athlete curve for Part A
base_athlete = ATHLETE_PRESETS["Competitive Cyclist (MLSS ~320 W)"]
athlete = base_athlete
data = simulate_step_test(athlete=athlete, protocol=protocol, noise=noise, seed=int(st.session_state["lac_seed"]))

athlete_dict = {
    "name": athlete.name,
    "baseline_lac": athlete.baseline_lac,
    "dip_amplitude": athlete.dip_amplitude,
    "dip_ref_power": athlete.dip_ref_power,
    "dip_scale": athlete.dip_scale,
    "rise_amplitude": athlete.rise_amplitude,
    "rise_anchor_power": athlete.rise_anchor_power,
    "rise_scale": athlete.rise_scale,
}
protocol_dict = {
    "start_power": protocol.start_power,
    "step_size": protocol.step_size,
    "n_steps": protocol.n_steps,
    "step_duration_min": protocol.step_duration_min,
}
noise_dict = {
    "power_abs_sd": noise.power_abs_sd,
    "power_rel_cv": noise.power_rel_cv,
    "lac_abs_sd": noise.lac_abs_sd,
    "lac_rel_cv": noise.lac_rel_cv,
    "lac_floor": noise.lac_floor,
    "time_sd_s": noise.time_sd_s,
    "ergometer_spec": noise.ergometer_spec,
}

# ---------------------------------------------------------------------------
# Page Header & Strict Top-Level Separation: Part A vs. Part B
# ---------------------------------------------------------------------------

render_page_header(
    module_badge="MODULE 1 — BLOOD LACTATE STEP TESTING",
    title="Lactate Step-Test Uncertainty Explorer",
    subtitle=(
        "Strictly separates **Part A (Pure Method & Device/Statistical Uncertainty on a static curve)** from "
        "**Part B (Domain-Separated Physiological Kinetics, Established Efflux Lag & Combined Test-Related Monte Carlo)**—"
        "always on a **Time (min/s) + synced Power staircase** axis."
    ),
)

active_track = st.radio(
    "Select Analysis Track (Strictly Separated)",
    options=[
        "Part A — Pure Method & Statistical Uncertainty (Static Curve)",
        "Part B — Physiological Test-Related Uncertainty & Combined Monte Carlo",
    ],
    index=0,
    horizontal=True,
    key="lac_track_selector",
)

# ===========================================================================
# PART A — PURE METHOD & STATISTICAL UNCERTAINTY
# ===========================================================================
if active_track.startswith("Part A"):
    st.caption(
        "**Part A Scope:** Isolates pure measurement device errors (Lactate Meter + Ergometer Power + Sampling Time) "
        "and statistical/regression uncertainty on a **static underlying curve** (zero physiological lag or step-duration kinetics)."
    )

    tab_a1, tab_a2, tab_a3, tab_a4, tab_a5 = st.tabs(
        [
            "A1: Raw Step Test (Time + Power)",
            "A2: Device & Sampling Uncertainty",
            "A3: LT1 & The Noise Floor",
            "A4: Piecewise Line Fits (Illustrative)",
            "A5: Pure Statistical & Device LT2 MC",
        ]
    )

    # -----------------------------------------------------------------------
    # A1 — Raw Step Test (Time + Power)
    # -----------------------------------------------------------------------
    with tab_a1:
        st.subheader("A1: Raw Step Test on Time Axis + Synced Power Staircase")
        st.markdown(
            "Every graded cycling step test unfolds in **Time** while the ergometer steps through discrete wattages. "
            "Even if blood lactate followed an idealized **static smooth curve** with an initial low-intensity dip, "
            "the lab only observes a sparse sequence of end-of-step capillary samples."
        )

        c1, c2 = st.columns([1.2, 1.2])
        show_true_a1 = c1.checkbox("Reveal Static True Curve L_true(P)", value=True, key="a1_true")
        show_err_a1 = c2.checkbox("Show Device Error Bars", value=False, key="a1_err")

        st.plotly_chart(
            plot_step_test_time_plotly(
                data=data,
                athlete=athlete,
                protocol=protocol,
                show_true_curve=show_true_a1,
                show_error_bars=show_err_a1,
                title=f"Raw Lactate Step Test ({protocol.n_steps} × {protocol.step_size:.0f} W, {protocol.step_duration_min:.0f}-min steps)",
            ),
            width="stretch",
        )

        p_min_dip, l_min_dip = athlete.true_minimum(protocol.min_power, protocol.max_power)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Test Duration", f"{protocol.total_duration_min:.0f} min", f"{protocol.n_steps} × {protocol.step_duration_s:.0f} s")
        k2.metric("Power Span", f"{protocol.min_power:.0f}–{protocol.max_power:.0f} W", f"+{protocol.step_size:.0f} W / step")
        k3.metric("True Initial Dip Min", f"{p_min_dip:.0f} W", f"{l_min_dip:.2f} mmol/L")
        k4.metric("Peak Measured Lactate", f"{float(np.max(data.lac_obs)):.2f} mmol/L")

        with st.expander("Inspect Stage-by-Stage Simulated Step-Test Data", expanded=False):
            st.dataframe(data.to_dataframe().round(2), width="stretch", hide_index=True)

        render_export_buttons(
            lambda: plot_step_test_time_mpl(data, athlete, protocol, show_true_curve=show_true_a1, show_error_bars=show_err_a1),
            stem="fig_a1_raw_step_test_time",
            key_prefix="exp_lac_a1",
        )

        render_references_expander(
            explanation_md=(
                "Graded exercise tests discretize a continuous, smoothly curving metabolic response into a limited "
                "number of stages separated by 20–40 W and 1–8 minutes (Bentley et al., 2007). At low aerobic "
                "intensities, enhanced oxidative clearance commonly produces an initial dip below resting/warm-up "
                "lactate before concentrations accelerate nonlinearly across the heavy and severe domains "
                "(Faude et al., 2009; Jamnick et al., 2018)."
            ),
            citations=[
                "Bentley, D. J., Newell, J., & Bishop, D. (2007). Incremental exercise test design and analysis: implications for performance diagnostics in endurance athletes. *Sports Medicine*, 37(7), 575–586.",
                "Faude, O., Kindermann, W., & Meyer, T. (2009). Lactate threshold concepts: how valid are they? *Sports Medicine*, 39(6), 469–490.",
                "Jamnick, N. A., Botella, J., Pyne, D. B., & Bishop, D. J. (2018). Manipulating graded exercise test variables affects the validity of the lactate threshold and $\\dot{V}O_{2\\text{peak}}$. *PLoS ONE*, 13(7), e0199794.",
            ],
        )

    # -----------------------------------------------------------------------
    # A2 — Measurement Device & Sampling Uncertainty
    # -----------------------------------------------------------------------
    with tab_a2:
        st.subheader("A2: Physical Device & Sampling Error Budget")
        st.markdown(
            "Every single stage sample is perturbed by **three concrete test-related measurement sources**: "
            "(1) **Lactate Meter error** $\\sigma_{\\text{meter}}(L) = \\sqrt{\\sigma_0^2 + (\\text{CV}\\cdot L)^2}$, "
            "(2) **Ergometer Power output error** (actual delivered wattage deviates from nominal target), and "
            "(3) **Time of Measurement jitter** ($\\pm\\sigma_t$ seconds around nominal step end)."
        )

        c1, c2, c3 = st.columns([1.0, 1.2, 1.0])
        if c1.button("Re-run Same Athlete", width="stretch", key="a2_rerun"):
            st.session_state["lac_seed"] = int(st.session_state["lac_seed"]) + 1
            st.rerun()
        overlay_5 = c2.checkbox("Overlay 5 repeated tests (same athlete)", value=True, key="a2_overlay5")
        show_true_a2 = c3.checkbox("Show Static True Curve", value=True, key="a2_true")

        ghost_runs = (
            [
                simulate_step_test(athlete, protocol, noise, seed=int(st.session_state["lac_seed"]) + 1000 + i)
                for i in range(5)
            ]
            if overlay_5
            else None
        )

        st.plotly_chart(
            plot_step_test_time_plotly(
                data=data,
                athlete=athlete,
                protocol=protocol,
                show_true_curve=show_true_a2,
                show_error_bars=True,
                ghost_runs=ghost_runs,
                title="Test-Retest Scatter from Pure Device & Sampling Errors (Same Athlete, Same Day)",
            ),
            width="stretch",
        )

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "1. Lactate Meter SD (at 2 & 4 mmol/L)",
            f"±{noise.lactate_sd(2.0):.2f} / ±{noise.lactate_sd(4.0):.2f} mmol/L",
            f"σ₀={lac_abs_sd:.2f}, CV={lac_rel_cv_pct:.1f}%",
        )
        m2.metric(
            "2. Ergometer Power SD (at 200 & 350 W)",
            f"±{noise.power_sd(200.0):.1f} / ±{noise.power_sd(350.0):.1f} W",
            f"Spec: ±{erg_error_pct:.2f}% (>100 W)",
        )
        m3.metric(
            "3. Sampling Time Jitter (σ_t)",
            f"±{time_sd_s} s",
            "Feeds directly into ODR sx & Part B",
        )

        render_export_buttons(
            lambda: plot_step_test_time_mpl(data, athlete, protocol, show_true_curve=show_true_a2, show_error_bars=True, ghost_runs=ghost_runs),
            stem="fig_a2_device_sampling_uncertainty",
            key_prefix="exp_lac_a2",
        )

        render_references_expander(
            explanation_md=(
                "Even with zero biological day-to-day fluctuation, capillary lactate sampling combines heteroscedastic "
                "analyzer imprecision (both an additive baseline floor $\\sigma_0$ and a concentration-proportional CV; "
                "Bonaventura et al., 2015), ergometer mechanical power accuracy tolerances (typically $\\pm 2\\%$ above "
                "100 W and $\\pm 2$ W below 100 W for research-grade ergometers such as the Lode Excalibur Sport and "
                "Cyclus2), and finite blood-sampling timing jitter ($\\sigma_t$). Because delivered power deviates from "
                "nominal target power, the athlete's true lactate is evaluated at $P_{\\text{actual}, i}$ while the "
                "report records $P_{\\text{target}, i}$."
            ),
            citations=[
                "Bonaventura, J. M., Sharpe, K., Knight, E., Fuller, K. L., Tanner, R. K., & Gore, C. J. (2015). Reliability and accuracy of six hand-held blood lactate analysers. *Journal of Sports Science & Medicine*, 14(1), 203–214.",
                "Ergometer workload accuracy specification: Lode Excalibur Sport & Cyclus2 ($\\pm 2\\%$ above 100 W; $\\pm 2$ W below 100 W).",
            ],
        )

    # -----------------------------------------------------------------------
    # A3 — LT1 & The Noise Floor
    # -----------------------------------------------------------------------
    with tab_a3:
        st.subheader("A3: LT1 & The Low-Intensity Noise Floor")
        st.markdown(
            "In the flat/dipping aerobic zone, the true slope $dL/dP$ is tiny (or negative). By horizontal error "
            "propagation $\\Delta P \\approx \\Delta L / (dL/dP)$, a tiny $\\pm 0.15\\text{ mmol/L}$ meter error "
            "explodes into tens of Watts of LT1 scatter—and an initial dip biases *Baseline + Δ* above *Minimum + Δ*."
        )

        method_options = {
            "baseline_plus_0.5": "Rise above first step (Baseline + Δ)",
            "min_plus_0.5": "Rise above minimum (Min + Δ)",
            "fixed_2.0": "Fixed 2.0 mmol/L",
            "first_rise_0.4": "First step rise ≥ 0.4 mmol/L",
        }
        selected_lt1_methods = st.multiselect(
            "Select LT1 Definitions to Compare",
            options=list(method_options.keys()),
            default=["baseline_plus_0.5", "min_plus_0.5", "fixed_2.0"],
            format_func=lambda k: method_options[k],
            key="a3_lt1_methods",
        )
        if not selected_lt1_methods:
            selected_lt1_methods = ["min_plus_0.5"]

        c1, c2, c3, c4 = st.columns(4)
        lt1_delta = c1.slider("Delta Δ (mmol/L)", 0.2, 1.0, 0.5, 0.1, key="a3_delta")
        lt1_fixed = c2.slider("Fixed Level (mmol/L)", 1.5, 2.5, 2.0, 0.1, key="a3_fixed")
        lt1_step_rise = c3.slider("Step-Rise Cutoff (mmol/L)", 0.2, 0.8, 0.4, 0.05, key="a3_rise")
        lt1_n_sim = c4.slider("Monte Carlo Tests (N)", 100, 1000, 500, 100, key="a3_nsim")

        methods_tuple = tuple(selected_lt1_methods)
        lt1_ests = detect_all_lt1(
            data.power_obs,
            data.lac_obs,
            methods=methods_tuple,
            delta=lt1_delta,
            fixed_level=lt1_fixed,
            step_rise=lt1_step_rise,
        )
        _ = true_lt1_references(
            athlete, protocol, methods=methods_tuple, delta=lt1_delta, fixed_level=lt1_fixed, step_rise=lt1_step_rise
        )
        lt1_mc = _cached_lt1_mc(
            athlete_dict=athlete_dict,
            protocol_dict=protocol_dict,
            noise_dict=noise_dict,
            methods=methods_tuple,
            n_sim=lt1_n_sim,
            seed=int(st.session_state["lac_seed"]),
            delta=lt1_delta,
            fixed_level=lt1_fixed,
            step_rise=lt1_step_rise,
        )

        st.plotly_chart(plot_lt1_time_plotly(data, athlete, protocol, lt1_ests), width="stretch")
        st.plotly_chart(plot_lt1_mc_plotly(lt1_mc), width="stretch")

        lt1_rows = []
        for m, st_mc in lt1_mc.results.items():
            est = lt1_ests[m]
            lt1_rows.append(
                {
                    "LT1 Definition": st_mc.label,
                    "True Static Curve (W)": round(st_mc.true_continuous, 1) if st_mc.true_continuous is not None else np.nan,
                    "Current Test (W)": round(est.power, 1) if est.power is not None else np.nan,
                    "MC Median (W)": round(st_mc.median, 1) if st_mc.n_valid > 0 else np.nan,
                    "MC SD (W)": round(st_mc.sd, 1) if st_mc.n_valid > 0 else np.nan,
                    "MC 95% Range (W)": f"[{st_mc.ci_95_low:.1f}, {st_mc.ci_95_high:.1f}]" if st_mc.n_valid > 0 else "N/A",
                    "95% Spread (W)": round(st_mc.width_95, 1) if st_mc.n_valid > 0 else np.nan,
                }
            )
        st.dataframe(pd.DataFrame(lt1_rows), width="stretch", hide_index=True)

        render_export_buttons(
            lambda: plot_lt1_combined_mpl(data, athlete, protocol, lt1_ests, lt1_mc),
            stem="fig_a3_lt1_noise_floor",
            key_prefix="exp_lac_a3",
        )

        render_references_expander(
            explanation_md=(
                "More than two dozen mathematical definitions of LT1 coexist in sports science (Faude et al., 2009). "
                "Because the aerobic baseline is nearly flat, small lactate meter errors project horizontally across "
                "multiple 30 W steps. Furthermore, definitions anchored to the first stage (*Baseline + 0.5 mmol/L*) "
                "disagree systematically with *Minimum + 0.5 mmol/L* whenever an initial low-intensity dip occurs, "
                "and fixed 2.0 mmol/L thresholds shift wildly across athletes and protocols (Jamnick et al., 2018)."
            ),
            citations=[
                "Faude, O., Kindermann, W., & Meyer, T. (2009). Lactate threshold concepts: how valid are they? *Sports Medicine*, 39(6), 469–490.",
                "Jamnick, N. A., Botella, J., Pyne, D. B., & Bishop, D. J. (2018). Manipulating graded exercise test variables affects the validity of the lactate threshold and $\\dot{V}O_{2\\text{peak}}$. *PLoS ONE*, 13(7), e0199794.",
            ],
        )

    # -----------------------------------------------------------------------
    # A4 — Piecewise Line Fits (Illustrative Method)
    # -----------------------------------------------------------------------
    with tab_a4:
        st.subheader("A4: Piecewise Two-Line Fits (Illustrative Inflection Mechanics)")
        render_methodological_disclaimer()

        n_stages = len(data.power_obs)
        auto_fit = find_best_split(
            data.power_obs,
            data.lac_obs,
            data.power_sd,
            data.lac_sd,
            method=fit_method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
        )

        # Initialize manual Line 1 / Line 2 1-based stage range sliders cleanly
        default_l1 = (1, int(auto_fit.split_idx))
        default_l2 = (int(auto_fit.split_idx) + 1, n_stages)

        if (
            "a4_l1_range" not in st.session_state
            or st.session_state["a4_l1_range"][1] > n_stages
            or st.session_state["a4_l1_range"][1] - st.session_state["a4_l1_range"][0] < 2
        ):
            st.session_state["a4_l1_range"] = default_l1
        if (
            "a4_l2_range" not in st.session_state
            or st.session_state["a4_l2_range"][1] > n_stages
            or st.session_state["a4_l2_range"][1] - st.session_state["a4_l2_range"][0] < 2
        ):
            st.session_state["a4_l2_range"] = default_l2

        def _apply_auto_cut() -> None:
            st.session_state["a4_l1_range"] = (1, int(auto_fit.split_idx))
            st.session_state["a4_l2_range"] = (int(auto_fit.split_idx) + 1, n_stages)

        c1, c2, c3 = st.columns([1.3, 1.3, 0.9])
        l1_sel = c1.slider(
            "Line 1 Stage Range (≥ 3 stages)",
            min_value=1,
            max_value=n_stages,
            step=1,
            key="a4_l1_range",
        )
        l2_sel = c2.slider(
            "Line 2 Stage Range (≥ 3 stages)",
            min_value=1,
            max_value=n_stages,
            step=1,
            key="a4_l2_range",
        )
        c3.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        c3.button("Auto-Cut (Min χ²)", width="stretch", key="a4_autocut_btn", on_click=_apply_auto_cut)

        # Guard >= 3 points per line (1-based inclusive -> Python half-open [start-1, end))
        l1_start_0 = max(0, int(l1_sel[0]) - 1)
        l1_end_0 = min(n_stages, max(l1_start_0 + 3, int(l1_sel[1])))
        if l1_end_0 - l1_start_0 < 3:
            l1_start_0 = max(0, l1_end_0 - 3)
        l2_start_0 = max(0, int(l2_sel[0]) - 1)
        l2_end_0 = min(n_stages, max(l2_start_0 + 3, int(l2_sel[1])))
        if l2_end_0 - l2_start_0 < 3:
            l2_start_0 = max(0, l2_end_0 - 3)

        active_fit = fit_piecewise_ranges(
            data.power_obs,
            data.lac_obs,
            data.power_sd,
            data.lac_sd,
            line1_range=(l1_start_0, l1_end_0),
            line2_range=(l2_start_0, l2_end_0),
            method=fit_method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
        )

        if not active_fit.valid:
            st.error(f"Degenerate intersection detected (`{active_fit.status}`). Adjust ranges or click Auto-Cut.")

        st.plotly_chart(
            plot_piecewise_time_plotly(
                data=data,
                fit=active_fit,
                protocol=protocol,
                athlete=athlete,
                show_true_curve=True,
                show_error_bars=True,
            ),
            width="stretch",
        )

        # Live parameter table (n, dof, t-multiplier, slope ± CI, intercept ± CI)
        def _line_row(name: str, lf) -> dict[str, object]:
            se_m = float(np.sqrt(max(0.0, lf.cov_scaled[0, 0])))
            # Transform shifted intercept covariance back to unshifted b = b_s - m * x0
            # Var(b) = Var(b_s) + x0^2 Var(m) - 2 x0 Cov(m, b_s)
            var_b = float(
                lf.cov_scaled[1, 1] + (lf.x0 ** 2) * lf.cov_scaled[0, 0] - 2.0 * lf.x0 * lf.cov_scaled[0, 1]
            )
            se_b = float(np.sqrt(max(0.0, var_b)))
            return {
                "Segment": name,
                "n": lf.n_points,
                "dof (n − 2)": lf.dof,
                "t-multiplier": round(lf.t_crit, 2),
                "Slope m ± CI (mmol/L per 100 W)": f"{lf.slope * 100.0:.2f} ± {lf.t_crit * se_m * 100.0:.2f}",
                "Intercept b ± CI (mmol/L)": f"{lf.intercept_unshifted:.2f} ± {lf.t_crit * se_b:.2f}",
                "Reduced χ² (res_var)": round(lf.res_var, 2),
            }

        seg_df = pd.DataFrame(
            [
                _line_row(f"Line 1 (Stages {l1_start_0 + 1}–{l1_end_0})", active_fit.line1),
                _line_row(f"Line 2 (Stages {l2_start_0 + 1}–{l2_end_0})", active_fit.line2),
            ]
        )
        st.dataframe(seg_df, width="stretch", hide_index=True)

        k1, k2, k3, k4 = st.columns(4)
        if active_fit.valid:
            t_lt2_min = float(protocol.power_to_time_s(active_fit.x_star)) / 60.0
            k1.metric("Estimated LTP2", f"{active_fit.x_star:.1f} W", f"at {t_lt2_min:.1f} min ({active_fit.y_star:.2f} mmol/L)")
            k2.metric("Uncertainty Half-Width", f"±{active_fit.ci_half_width:.1f} W", f"Full width: {active_fit.ci_width:.1f} W")
            k3.metric("Delta-Method SE(x*)", f"{active_fit.se_x_star:.1f} W")
            k4.metric("Welch–Satterthwaite ν_eff", f"{active_fit.dof_eff:.2f}", f"t_crit = {active_fit.t_crit:.2f}")
        else:
            k1.metric("Estimated LTP2", "Degenerate")
            k2.metric("Status", active_fit.status)

        render_export_buttons(
            lambda: plot_piecewise_time_mpl(data, active_fit, protocol, athlete=athlete),
            stem="fig_a4_piecewise_time_fit",
            key_prefix="exp_lac_a4",
        )

        render_references_expander(
            explanation_md=(
                "Piecewise linear regression (LTP2; Hofmann et al., 1997; Binder et al., 2008) estimates an "
                "inflection point by intersecting two straight lines fitted to small subsets of stages. Because "
                "each line typically contains only 3–6 points ($\\text{dof} = n - 2 = 1$ to $4$), both slopes and "
                "intercepts carry wide Student-$t$ confidence bands that flare right where the lines meet. "
                "Alternative mathematical algorithms—such as **Dmax** (Cheng et al., 1992), **modified Dmax** "
                "(Bishop et al., 1998), fixed 4 mmol/L, or log-log transformations—do **not** solve this problem: "
                "they merely re-weight the same noisy stage samples and remain equally vulnerable to measurement "
                "imprecision, starting/ending power truncation, and stage-duration bias (Faude et al., 2009; Jamnick et al., 2018)."
            ),
            citations=[
                "Hofmann, P., Pokan, R., von Duvillard, S. P., Seibert, F. J., Zweiker, R., & Schmid, P. (1997). Heart rate performance curve during incremental cycle ergometer exercise in healthy young male subjects. *Medicine & Science in Sports & Exercise*, 29(6), 762–768.",
                "Binder, R. K., Wonisch, M., Corra, U., Cohen-Solal, A., Vanhees, L., Saner, H., & Schmid, J. P. (2008). Methodological approach to the first and second lactate threshold in incremental cardiopulmonary exercise testing. *European Journal of Cardiovascular Prevention & Rehabilitation*, 15(6), 726–734.",
                "Cheng, B., Kuipers, H., Snyder, A. C., Keizer, H. A., Jeukendrup, A., & Hesselink, M. (1992). A new approach for the determination of ventilatory and lactate thresholds. *International Journal of Sports Medicine*, 13(7), 518–522.",
                "Bishop, D., Jenkins, D. G., & Mackinnon, L. T. (1998). The relationship between plasma lactate parameters, $W_{\\text{peak}}$ and 1-h cycling performance in women. *Medicine & Science in Sports & Exercise*, 30(8), 1270–1275.",
                "Faude, O., Kindermann, W., & Meyer, T. (2009). Lactate threshold concepts: how valid are they? *Sports Medicine*, 39(6), 469–490.",
                "Jamnick, N. A., Botella, J., Pyne, D. B., & Bishop, D. J. (2018). Manipulating graded exercise test variables affects the validity of the lactate threshold and $\\dot{V}O_{2\\text{peak}}$. *PLoS ONE*, 13(7), e0199794.",
            ],
        )

    # -----------------------------------------------------------------------
    # A5 — Pure Statistical & Device LT2 Uncertainty
    # -----------------------------------------------------------------------
    with tab_a5:
        st.subheader("A5: Pure Statistical & Device LT2 Uncertainty (Analytical + Monte Carlo)")
        st.markdown(
            "Strictly isolating **Part A** (static curve + Lactate Meter + Ergometer Power + Sampling Time + "
            "regression statistics): compare analytical full-covariance propagation (**95% Welch–Satterthwaite Student-$t$** "
            "vs. naive **±1σ**) against a Monte Carlo fan & distribution under **Fixed Windows** vs. **Re-run Auto-Cut Each Draw**."
        )

        # Analytical assumption comparison on current active ranges from A4
        fit_1s_meas = fit_piecewise_ranges(
            data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
            line1_range=(l1_start_0, l1_end_0), line2_range=(l2_start_0, l2_end_0),
            method=fit_method, cov_mode="measurement", interval_mode="1sigma",
        )
        fit_95_meas = fit_piecewise_ranges(
            data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
            line1_range=(l1_start_0, l1_end_0), line2_range=(l2_start_0, l2_end_0),
            method=fit_method, cov_mode="measurement", interval_mode="95ci",
        )
        fit_95_lof = fit_piecewise_ranges(
            data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
            line1_range=(l1_start_0, l1_end_0), line2_range=(l2_start_0, l2_end_0),
            method=fit_method, cov_mode="lack_of_fit", interval_mode="95ci",
        )

        st.markdown("#### 1. Analytical Full-Covariance Propagation (Single Test: ±1σ vs. 95% Student-t)")
        comp_df = pd.DataFrame(
            [
                {
                    "Statistical Assumption": "Naive: ±1σ, Pure Measurement",
                    "SE(x*) (W)": round(fit_1s_meas.se_x_star, 1) if fit_1s_meas.valid else np.nan,
                    "Multiplier": round(fit_1s_meas.t_crit, 2) if fit_1s_meas.valid else np.nan,
                    "Interval (W)": f"[{fit_1s_meas.ci_low:.1f}, {fit_1s_meas.ci_high:.1f}]" if fit_1s_meas.valid else "—",
                    "Total Width (W)": round(fit_1s_meas.ci_width, 1) if fit_1s_meas.valid else np.nan,
                },
                {
                    "Statistical Assumption": "95% Welch–Satterthwaite t, Pure Measurement",
                    "SE(x*) (W)": round(fit_95_meas.se_x_star, 1) if fit_95_meas.valid else np.nan,
                    "Multiplier": round(fit_95_meas.t_crit, 2) if fit_95_meas.valid else np.nan,
                    "Interval (W)": f"[{fit_95_meas.ci_low:.1f}, {fit_95_meas.ci_high:.1f}]" if fit_95_meas.valid else "—",
                    "Total Width (W)": round(fit_95_meas.ci_width, 1) if fit_95_meas.valid else np.nan,
                },
                {
                    "Statistical Assumption": "Honest Default: 95% Student-t + Lack-of-Fit Scaling",
                    "SE(x*) (W)": round(fit_95_lof.se_x_star, 1) if fit_95_lof.valid else np.nan,
                    "Multiplier": round(fit_95_lof.t_crit, 2) if fit_95_lof.valid else np.nan,
                    "Interval (W)": f"[{fit_95_lof.ci_low:.1f}, {fit_95_lof.ci_high:.1f}]" if fit_95_lof.valid else "—",
                    "Total Width (W)": round(fit_95_lof.ci_width, 1) if fit_95_lof.valid else np.nan,
                },
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

        st.markdown("#### 2. Monte Carlo Fan & Distribution (Fixed Windows vs. Re-Run Auto-Cut Each Draw)")
        c1, c2 = st.columns([1.2, 1.0])
        mc_n_sim = c1.slider("Monte Carlo Re-Tests (N)", 100, 1000, 400, 50, key="a5_nsim")
        run_auto_cmp = c2.checkbox("Overlay Re-Run Auto-Cut Each Draw (Model-Selection Uncertainty)", value=True, key="a5_auto")

        with st.spinner("Running Part A pure statistical & device Monte Carlo..."):
            mc_fixed = _cached_lt2_mc(
                athlete_dict=athlete_dict,
                protocol_dict=protocol_dict,
                noise_dict=noise_dict,
                n_sim=mc_n_sim,
                seed=int(st.session_state["lac_seed"]),
                split_mode="fixed",
                line1_range=(l1_start_0, l1_end_0),
                line2_range=(l2_start_0, l2_end_0),
                method=fit_method,
                cov_mode=cov_mode,
                interval_mode=interval_mode,
            )
            mc_auto = (
                _cached_lt2_mc(
                    athlete_dict=athlete_dict,
                    protocol_dict=protocol_dict,
                    noise_dict=noise_dict,
                    n_sim=mc_n_sim,
                    seed=int(st.session_state["lac_seed"]),
                    split_mode="auto",
                    line1_range=None,
                    line2_range=None,
                    method=fit_method,
                    cov_mode=cov_mode,
                    interval_mode=interval_mode,
                )
                if run_auto_cmp
                else None
            )

        # Monte Carlo Fan on Time + Power Staircase
        fan_source = mc_auto if (mc_auto is not None and len(mc_auto.sample_fits) > 0) else mc_fixed
        st.plotly_chart(
            plot_piecewise_time_plotly(
                data=data,
                fit=active_fit,
                protocol=protocol,
                athlete=athlete,
                show_true_curve=True,
                show_error_bars=False,
                fan_fits=fan_source.sample_fits,
                title=f"Part A Monte Carlo Fan (35 Repeated Fits on Same Static Curve, {protocol.step_duration_min:.0f}-min Steps)",
            ),
            width="stretch",
        )

        # Histogram + degenerate audit
        st.plotly_chart(
            plot_lt2_monte_carlo_plotly(mc_fixed, mc_auto=mc_auto, single_fit=fit_95_lof),
            width="stretch",
        )

        mc_rows = []
        for lbl, res in [(f"Fixed Windows (L1:{l1_start_0 + 1}–{l1_end_0}, L2:{l2_start_0 + 1}–{l2_end_0})", mc_fixed)] + (
            [("Re-Run Auto-Cut Each Draw", mc_auto)] if mc_auto is not None else []
        ):
            mc_rows.append(
                {
                    "Mode": lbl,
                    "Valid / Total": f"{res.n_valid} / {res.n_total}",
                    "Degenerate (m₁≥m₂ | Out-of-Range)": f"{res.n_degenerate_slope} | {res.n_degenerate_out_of_range}",
                    "MC Mean (W)": round(res.mean, 1) if res.n_valid else np.nan,
                    "MC SD (W)": round(res.sd, 1) if res.n_valid else np.nan,
                    "Empirical 95% Range (W)": f"[{res.ci_95_low:.1f}, {res.ci_95_high:.1f}]" if res.n_valid else "—",
                    "Empirical 95% Width (W)": round(res.width_95, 1) if res.n_valid else np.nan,
                    "Median Analytical CI Width (W)": round(res.median_analytical_ci_width, 1) if res.n_valid else np.nan,
                }
            )
        st.dataframe(pd.DataFrame(mc_rows), width="stretch", hide_index=True)

        render_methodological_disclaimer()

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            render_export_buttons(
                lambda: plot_lt2_monte_carlo_mpl(mc_fixed, mc_auto=mc_auto, single_fit=fit_95_lof),
                stem="fig_a5_pure_stat_lt2_mc",
                key_prefix="exp_lac_a5a",
            )
        with col_e2:
            render_export_buttons(
                lambda: plot_interval_comparison_mpl(data, fit_1s_meas, fit_95_meas, fit_95_lof, athlete=athlete),
                stem="fig_a5_assumption_comparison",
                key_prefix="exp_lac_a5b",
            )

        render_references_expander(
            explanation_md=(
                "Part A isolates **purely methodological and device-induced uncertainty** on a fixed static curve: "
                "full $2\\times 2$ covariance Delta-method propagation combined with Welch–Satterthwaite effective "
                "degrees of freedom quantifies single-test intersection uncertainty, while Monte Carlo re-simulation "
                "exposes additional model-selection variance whenever the optimal cut-point jumps between stages across "
                "repeated tests (Draper & Smith, 1998; Bonaventura et al., 2015; Faude et al., 2009). Switch to "
                "**Part B** at the top of this page to layer in protocol-induced physiological kinetics and efflux lag."
            ),
            citations=[
                "Draper, N. R., & Smith, H. (1998). *Applied Regression Analysis* (3rd ed.). Wiley.",
                "Bonaventura, J. M., Sharpe, K., Knight, E., Fuller, K. L., Tanner, R. K., & Gore, C. J. (2015). Reliability and accuracy of six hand-held blood lactate analysers. *Journal of Sports Science & Medicine*, 14(1), 203–214.",
                "Hofmann, P., Pokan, R., von Duvillard, S. P., Seibert, F. J., Zweiker, R., & Schmid, P. (1997). Heart rate performance curve during incremental cycle ergometer exercise in healthy young male subjects. *Medicine & Science in Sports & Exercise*, 29(6), 762–768.",
                "Binder, R. K., Wonisch, M., Corra, U., Cohen-Solal, A., Vanhees, L., Saner, H., & Schmid, J. P. (2008). Methodological approach to the first and second lactate threshold in incremental cardiopulmonary exercise testing. *European Journal of Cardiovascular Prevention & Rehabilitation*, 15(6), 726–734.",
                "Faude, O., Kindermann, W., & Meyer, T. (2009). Lactate threshold concepts: how valid are they? *Sports Medicine*, 39(6), 469–490.",
            ],
        )

# ===========================================================================
# PART B — PHYSIOLOGICAL TEST-RELATED UNCERTAINTY & COMBINED MONTE CARLO
# ===========================================================================
else:
    st.caption(
        "**Part B Scope:** Strictly test-related physiological dynamics across intensity domains (Zone 1 < LT1, "
        "Zone 2 LT1–MLSS, Zone 3 > MLSS) + the established intensity-dependent muscle-to-capillary efflux lag "
        "(Jorfeldt et al., 1978; Freund et al., 1986, 1989). Excludes day-to-day biological/glycogen variability."
    )

    # Three clearly separated domain control expanders / columns
    st.markdown("#### Domain-Separated Physiological Kinetics & Established Efflux Lag Controls")
    zcol1, zcol2, zcol3 = st.columns(3)

    with zcol1:
        with st.expander("Zone 1 — Below LT1 (Moderate Domain)", expanded=True):
            lt1_true_w = st.slider("True LT1 Boundary (W)", 170, 270, 230, 5, key="b_lt1_w")
            z1_overshoot = st.slider(
                "Early-Lactate Overshoot (mmol/L)",
                0.0,
                0.80,
                0.30,
                0.05,
                help="Transient O₂-deficit spike from faster glycolysis (τ≈10 s) than VO₂ (τ≈30 s) (di Prampero, 1981).",
                key="b_z1_over",
            )
            z1_settle_tau = st.slider(
                "Zone 1 Settling τ (s)",
                60,
                300,
                150,
                15,
                help="Exponential clearance time constant back toward aerobic equilibrium.",
                key="b_z1_tau",
            )

    with zcol2:
        with st.expander("Zone 2 — Between LT1 & MLSS (Heavy Domain)", expanded=True):
            mlss_min = max(int(lt1_true_w) + 40, 260)
            mlss_true_w = st.slider(
                "True MLSS / LT2 Boundary (W)",
                mlss_min,
                380,
                max(mlss_min, 320),
                5,
                key="b_mlss_w",
            )
            z2_equil_tau = st.slider(
                "Zone 2 Equilibration τ (s)",
                60,
                420,
                240,
                15,
                help="Slow heavy-domain equilibration (~6–10 min to approach steady state; Foxdal et al., 1996).",
                key="b_z2_tau",
            )
            z2_early_tr = st.slider(
                "Modest Early Transient (mmol/L)",
                0.0,
                0.30,
                0.10,
                0.02,
                key="b_z2_early",
            )

    with zcol3:
        with st.expander("Zone 3 — Above MLSS & Efflux Lag (Severe)", expanded=True):
            z3_drift = st.slider(
                "Zone 3 Drift Rate (mmol/L/min per +30 W)",
                0.15,
                1.00,
                0.45,
                0.05,
                help="Continuous non-steady-state accumulation above MLSS (Jones et al., 2019).",
                key="b_z3_drift",
            )
            tau_lag_base = st.slider(
                "Baseline Efflux Lag τ_base (s)",
                20,
                70,
                40,
                5,
                help="Low-intensity muscle-to-capillary exchange time constant.",
                key="b_lag_base",
            )
            delta_tau_efflux = st.slider(
                "Severe-Domain Efflux Slowdown Δτ (s)",
                0,
                150,
                90,
                5,
                help="Established intensity-dependent efflux lag increase (Jorfeldt 1978; Freund 1986, 1989).",
                key="b_lag_delta",
            )

    phys = PhysiologyParams(
        lt1_true_w=float(lt1_true_w),
        mlss_true_w=float(mlss_true_w),
        z1_overshoot_mmol=float(z1_overshoot),
        z1_settle_tau_s=float(z1_settle_tau),
        z2_equil_tau_s=float(z2_equil_tau),
        z2_early_transient_mmol=float(z2_early_tr),
        z3_drift_rate_per_min=float(z3_drift),
        tau_lag_base_s=float(tau_lag_base),
        delta_tau_efflux_s=float(delta_tau_efflux),
    )
    phys_dict = {
        "lt1_true_w": phys.lt1_true_w,
        "mlss_true_w": phys.mlss_true_w,
        "z1_overshoot_mmol": phys.z1_overshoot_mmol,
        "z1_settle_tau_s": phys.z1_settle_tau_s,
        "z2_equil_tau_s": phys.z2_equil_tau_s,
        "z2_early_transient_mmol": phys.z2_early_transient_mmol,
        "z3_drift_rate_per_min": phys.z3_drift_rate_per_min,
        "tau_lag_base_s": phys.tau_lag_base_s,
        "delta_tau_efflux_s": phys.delta_tau_efflux_s,
    }

    tab_b1, tab_b2, tab_b3 = st.tabs(
        [
            "B1: Domain-by-Domain Kinetics Explorer",
            "B2: Step-Duration Shift & Sampling Timing",
            "B3: Combined Test-Related Monte Carlo (Part A vs A+B)",
        ]
    )

    # -----------------------------------------------------------------------
    # B1 — Domain-by-Domain Kinetics Explorer
    # -----------------------------------------------------------------------
    with tab_b1:
        st.subheader("B1: Within-Step Blood Lactate Kinetics by Intensity Domain")
        st.markdown(
            "Blood lactate does **not** jump instantaneously to a static value at each wattage. Below LT1 it exhibits "
            "an **early-lactate overshoot** that settles downward; between LT1 and MLSS it equilibrates slowly over "
            "6–10 minutes; above MLSS **no steady state exists** and sarcolemmal efflux hindrance widens the "
            "muscle-to-capillary lag $\\tau_{\\text{lag}}(P)$ from ~40 s toward ~130 s."
        )

        show_muscle_b1 = st.checkbox("Overlay Intramuscular L_muscle(t) to Visualize Efflux Lag", value=True, key="b1_muscle")

        zone_traces = simulate_zone_step_responses(phys, duration_s=600.0)
        st.plotly_chart(
            plot_zone_kinetics_plotly(
                zone_traces,
                step_duration_s=protocol.step_duration_s,
                time_sd_s=max(5.0, float(time_sd_s)),
                show_muscle=show_muscle_b1,
            ),
            width="stretch",
        )

        # Quantify opposite sampling slope signs at selected step duration
        z1_tr, z2_tr, z3_tr = zone_traces["zone1"], zone_traces["zone2"], zone_traces["zone3"]
        t_idx = int(min(len(z1_tr.time_s) - 2, max(1, round(protocol.step_duration_s))))
        slope_z1_15 = float(z1_tr.lac_blood[min(len(z1_tr.time_s) - 1, t_idx + 15)] - z1_tr.lac_blood[t_idx])
        slope_z2_15 = float(z2_tr.lac_blood[min(len(z2_tr.time_s) - 1, t_idx + 15)] - z2_tr.lac_blood[t_idx])
        slope_z3_15 = float(z3_tr.lac_blood[min(len(z3_tr.time_s) - 1, t_idx + 15)] - z3_tr.lac_blood[t_idx])

        k1, k2, k3 = st.columns(3)
        k1.metric("Zone 1 (+15 s Late Sample Δ)", f"{slope_z1_15:+.2f} mmol/L", f"τ_lag = {z1_tr.tau_lag_s:.0f} s")
        k2.metric("Zone 2 (+15 s Late Sample Δ)", f"{slope_z2_15:+.2f} mmol/L", f"τ_lag = {z2_tr.tau_lag_s:.0f} s")
        k3.metric("Zone 3 (+15 s Late Sample Δ)", f"{slope_z3_15:+.2f} mmol/L", f"τ_lag = {z3_tr.tau_lag_s:.0f} s")

        st.markdown("#### Full Step Test (Zero Device Noise) & 1-min vs. 3-min vs. 6-min Overlay")
        sim_active = simulate_physiological_step_test(protocol, phys, noise=noise, apply_device_noise=False)
        sims_compare = {
            dur: simulate_physiological_step_test(
                StepProtocol(
                    start_power=protocol.start_power,
                    step_size=protocol.step_size,
                    n_steps=protocol.n_steps,
                    step_duration_min=dur / 60.0,
                ),
                phys,
                noise=noise,
                apply_device_noise=False,
            )
            for dur in (60, 180, 360)
        }

        st.plotly_chart(plot_phys_step_test_plotly(sim_active, show_muscle=show_muscle_b1), width="stretch")
        st.plotly_chart(plot_duration_curves_plotly(sims_compare), width="stretch")

        render_export_buttons(
            lambda: plot_zone_kinetics_mpl(
                zone_traces,
                step_duration_s=protocol.step_duration_s,
                time_sd_s=max(5.0, float(time_sd_s)),
                show_muscle=show_muscle_b1,
            ),
            stem="fig_b1_zone_kinetics",
            key_prefix="exp_lac_b1",
        )

        render_references_expander(
            explanation_md=(
                "**Zone 1 (Moderate Domain, $P \\le P_{\\text{LT1}}$):** At step onset, glycolysis activates faster "
                "($\\tau_{\\text{glyc}} \\approx 10\\text{ s}$) than mitochondrial oxidative phosphorylation "
                "($\\tau_{O_2} \\approx 30\\text{ s}$), creating an 'early lactate' transient that peaks and then "
                "decays back toward low equilibrium (di Prampero, 1981).\n\n"
                "**Zone 2 (Heavy Domain, $P_{\\text{LT1}} < P \\le P_{\\text{MLSS}}$):** Blood lactate approaches an "
                "elevated steady state slowly (~6–10 min), remaining systematically underestimated inside short 1–3 min "
                "stages (Foxdal et al., 1996).\n\n"
                "**Zone 3 (Severe Domain, $P > P_{\\text{MLSS}}$):** No metabolic steady state exists; blood lactate "
                "rises continuously until exhaustion (Jones et al., 2019).\n\n"
                "**Established Intensity-Dependent Efflux Lag:** Sarcolemmal lactate release saturates at high "
                "intramuscular concentrations ('translocation hindrance'; Jorfeldt et al., 1978), and compartmental "
                "kinetics studies demonstrate a clear work-rate-dependent decrease in the muscle-to-blood exchange "
                "velocity constant $\\gamma_1$ (Freund et al., 1986, 1989; Goodwin et al., 2007), lengthening "
                "$\\tau_{\\text{lag}}(P)$ from ~40 s at low intensity to ~130 s above MLSS."
            ),
            citations=[
                "di Prampero, P. E. (1981). Energetics of muscular exercise. *Reviews of Physiology, Biochemistry and Pharmacology*, 89, 143–222.",
                "Foxdal, P., Sjödin, A., & Sjödin, B. (1996). Comparison of blood lactate concentrations obtained during incremental and constant intensity exercise. *International Journal of Sports Medicine*, 17(5), 360–365.",
                "Jones, A. M., Burnley, M., Black, M. I., Poole, D. C., & Vanhatalo, A. (2019). The maximal metabolic steady state: redefining the 'gold standard'. *Journal of Physiology*, 597(17), 4429–4441.",
                "Jorfeldt, L., Juhlin-Dannfelt, A., & Karlsson, J. (1978). Lactate release in relation to tissue lactate in human skeletal muscle during exercise. *Journal of Applied Physiology*, 44(3), 350–352.",
                "Freund, H., Oyono-Enguelle, S., Heitz, A., Marbach, J., Ott, C., Zouloumian, P., & Lampert, E. (1986). Work rate-dependent lactate kinetics after exercise in humans. *Journal of Applied Physiology*, 61(3), 932–939.",
                "Freund, H., Oyono-Enguelle, S., Heitz, A., Marbach, J., Ott, C., & Gartner, M. (1989). Effect of exercise duration on lactate kinetics after short muscular exercise. *European Journal of Applied Physiology*, 58(5), 534–542.",
                "Goodwin, M. L., Harris, J. E., Hernández, A., & Gladden, L. B. (2007). Blood lactate measurements and analysis during exercise: a guide for clinicians. *Journal of Diabetes Science and Technology*, 1(4), 558–569.",
            ],
        )

    # -----------------------------------------------------------------------
    # B2 — Step-Duration Shift & Sampling-Time Interaction
    # -----------------------------------------------------------------------
    with tab_b2:
        st.subheader("B2: How Step Duration & Sampling Timing Systematically Shift LT1 & LT2")
        st.markdown(
            "Even with **zero lactate meter error** and **zero ergometer error**, changing step duration from **1 min** "
            "to **8 min** systematically shifts the exact same cyclist's detected LT1 and LT2 power. Meanwhile, "
            "**Time of Measurement error** ($\\pm\\Delta t$) now interacts directly with the non-flat within-step slope!"
        )

        c1, c2, c3 = st.columns([1.2, 1.1, 1.0])
        b2_step_dur_s = c1.slider(
            "Interactive Step Length Explorer (s)",
            min_value=60,
            max_value=480,
            value=int(step_duration_s),
            step=30,
            format="%d s",
            key="b2_dur_slider",
        )
        b2_timing_offset = c2.slider(
            "Early / Late Sampling Offset (±s)",
            min_value=5,
            max_value=30,
            value=15,
            step=5,
            key="b2_timing_off",
        )
        b2_lt1_method = c3.selectbox(
            "LT1 Criterion",
            options=["min_plus_0.5", "baseline_plus_0.5", "fixed_2.0"],
            index=0,
            format_func=lambda k: LT1_METHOD_LABELS[k],
            key="b2_lt1_m",
        )

        sweep = _cached_duration_sweep(
            protocol_dict=protocol_dict,
            phys_dict=phys_dict,
            noise_dict=noise_dict,
            timing_offset_s=float(b2_timing_offset),
            lt1_method=b2_lt1_method,
            method=fit_method,
        )

        st.plotly_chart(
            plot_step_duration_shift_plotly(sweep, active_duration_s=float(b2_step_dur_s)),
            width="stretch",
        )

        # Live readout at the user's chosen interactive step length
        proto_b2 = StepProtocol(
            start_power=protocol.start_power,
            step_size=protocol.step_size,
            n_steps=protocol.n_steps,
            step_duration_min=b2_step_dur_s / 60.0,
        )
        sim_b2_nom = simulate_physiological_step_test(proto_b2, phys, noise=noise, apply_device_noise=False, timing_bias_s=0.0)
        sim_b2_late = simulate_physiological_step_test(
            proto_b2, phys, noise=noise, apply_device_noise=False, timing_bias_s=+float(b2_timing_offset)
        )
        d_b2 = sim_b2_nom.to_step_test_data()
        fit_b2 = find_best_split(d_b2.power_obs, d_b2.lac_obs, d_b2.power_sd, d_b2.lac_sd, method=fit_method)
        lt1_b2 = detect_all_lt1(d_b2.power_obs, d_b2.lac_obs, methods=(b2_lt1_method,))[b2_lt1_method]

        sev_mask = proto_b2.powers > phys.mlss_true_w
        mean_late_jump = float(np.mean(sim_b2_late.stage_lac_obs[sev_mask] - sim_b2_nom.stage_lac_obs[sev_mask])) if np.any(sev_mask) else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected Step Length", f"{b2_step_dur_s / 60.0:.1f} min", f"{b2_step_dur_s} s / stage")
        m2.metric(
            "Zero-Noise Detected LT1",
            f"{lt1_b2.power:.1f} W" if lt1_b2.valid and lt1_b2.power else "N/A",
            f"Bias vs True LT1: {lt1_b2.power - phys.lt1_true_w:+.1f} W" if lt1_b2.valid and lt1_b2.power else None,
        )
        m3.metric(
            "Zero-Noise Detected LTP2",
            f"{fit_b2.x_star:.1f} W" if fit_b2.valid else "N/A",
            f"Bias vs True MLSS: {fit_b2.x_star - phys.mlss_true_w:+.1f} W" if fit_b2.valid else None,
        )
        m4.metric(
            f"Severe-Domain +{b2_timing_offset} s Late Sample",
            f"{mean_late_jump:+.2f} mmol/L",
            "Mean lactate jump above MLSS",
        )

        render_export_buttons(
            lambda: plot_step_duration_shift_mpl(sim_b2_nom, sweep),
            stem="fig_b2_step_duration_shift",
            key_prefix="exp_lac_b2",
        )

        render_references_expander(
            explanation_md=(
                "Short 1–2 min stages terminate before slow heavy-domain equilibration and before muscle-to-capillary "
                "efflux catches up above MLSS, shifting the sampled lactate-vs-power curve rightward and causing "
                "threshold methods to systematically **overestimate** MLSS (Foxdal et al., 1996; Bentley et al., 2007; "
                "Jamnick et al., 2018). Conversely, longer 6–8 min stages accumulate far more severe-domain blood "
                "lactate per stage, shifting detected thresholds leftward. Because blood lactate is rising steeply "
                "throughout every severe-domain stage, taking a capillary drop just 15 seconds late reads measurably "
                "higher lactate even with a perfect analyzer (Goodwin et al., 2007; Jones et al., 2019)."
            ),
            citations=[
                "Foxdal, P., Sjödin, A., & Sjödin, B. (1996). Comparison of blood lactate concentrations obtained during incremental and constant intensity exercise. *International Journal of Sports Medicine*, 17(5), 360–365.",
                "Bentley, D. J., Newell, J., & Bishop, D. (2007). Incremental exercise test design and analysis: implications for performance diagnostics in endurance athletes. *Sports Medicine*, 37(7), 575–586.",
                "Jamnick, N. A., Botella, J., Pyne, D. B., & Bishop, D. J. (2018). Manipulating graded exercise test variables affects the validity of the lactate threshold and $\\dot{V}O_{2\\text{peak}}$. *PLoS ONE*, 13(7), e0199794.",
                "Jones, A. M., Burnley, M., Black, M. I., Poole, D. C., & Vanhatalo, A. (2019). The maximal metabolic steady state: redefining the 'gold standard'. *Journal of Physiology*, 597(17), 4429–4441.",
                "Goodwin, M. L., Harris, J. E., Hernández, A., & Gladden, L. B. (2007). Blood lactate measurements and analysis during exercise: a guide for clinicians. *Journal of Diabetes Science and Technology*, 1(4), 558–569.",
            ],
        )

    # -----------------------------------------------------------------------
    # B3 — Combined Total Test-Related Uncertainty (Part A vs. Part A + Part B)
    # -----------------------------------------------------------------------
    with tab_b3:
        st.subheader("B3: Combined Total Test-Related Uncertainty (Part A Only vs. Part A + Part B)")
        st.markdown(
            "Run a **strictly test-related Monte Carlo** comparing the exact same cyclist and chosen step protocol "
            f"(**{protocol.step_duration_min:.0f}-min × {protocol.step_size:.0f} W steps**) under:\n"
            "1. **Part A Only (Pure Method + Device Statistics):** Static idealized curve + Lactate Meter + Ergometer Power + Regression/Auto-cut.\n"
            "2. **Part A + Part B (Full Test-Related Uncertainty):** Adds domain kinetics + established Jorfeldt/Freund efflux lag + "
            "sampling-time interaction ($\\sigma_t$ sampling along moving $L_{\\text{blood}}(t)$)."
        )

        c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
        b3_n_sim = c1.slider("Monte Carlo Re-Tests (N)", 100, 1000, 300, 50, key="b3_nsim")
        b3_split_mode = c2.selectbox(
            "Piecewise Split Policy",
            options=["auto", "fixed"],
            index=0,
            format_func=lambda s: "Auto-Cut Each Draw" if s == "auto" else "Fixed Noiseless Split",
            key="b3_split",
        )
        b3_lt1_method = c3.selectbox(
            "LT1 Criterion",
            options=["min_plus_0.5", "baseline_plus_0.5", "fixed_2.0"],
            index=0,
            format_func=lambda k: LT1_METHOD_LABELS[k],
            key="b3_lt1_m",
        )

        with st.spinner("Running combined Part A vs. Part A + Part B test-related Monte Carlo..."):
            comb_mc = _cached_combined_mc(
                protocol_dict=protocol_dict,
                phys_dict=phys_dict,
                noise_dict=noise_dict,
                n_sim=b3_n_sim,
                split_mode=b3_split_mode,
                lt1_method=b3_lt1_method,
                method=fit_method,
                cov_mode=cov_mode,
                interval_mode=interval_mode,
                seed=int(st.session_state["lac_seed"]),
            )

        st.plotly_chart(plot_combined_test_mc_plotly(comb_mc), width="stretch")

        # Systematic protocol bias vs. random statistical/sampling spread breakdown table
        pa, pab = comb_mc.part_a, comb_mc.part_ab
        summary_df = pd.DataFrame(
            [
                {
                    "Track": "Part A Only (Static + Devices + Stats)",
                    "LT1 Bias vs True (W)": f"{pa.lt1_bias:+.1f}",
                    "LT1 95% Spread (W)": f"{pa.lt1_width95:.1f}",
                    "LT2 Bias vs MLSS (W)": f"{pa.lt2_bias:+.1f}",
                    "LT2 95% Spread (W)": f"{pa.lt2_width95:.1f}",
                    "LT2 95% Range (W)": f"[{pa.lt2_ci95[0]:.1f}, {pa.lt2_ci95[1]:.1f}]",
                    "LT2 RMSE vs MLSS (W)": f"{pa.lt2_rmse:.1f}",
                },
                {
                    "Track": "Part A + Part B (Full Test-Related)",
                    "LT1 Bias vs True (W)": f"{pab.lt1_bias:+.1f}",
                    "LT1 95% Spread (W)": f"{pab.lt1_width95:.1f}",
                    "LT2 Bias vs MLSS (W)": f"{pab.lt2_bias:+.1f}",
                    "LT2 95% Spread (W)": f"{pab.lt2_width95:.1f}",
                    "LT2 95% Range (W)": f"[{pab.lt2_ci95[0]:.1f}, {pab.lt2_ci95[1]:.1f}]",
                    "LT2 RMSE vs MLSS (W)": f"{pab.lt2_rmse:.1f}",
                },
            ]
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("True MLSS Reference", f"{phys.mlss_true_w:.0f} W", f"True LT1 = {phys.lt1_true_w:.0f} W")
        k2.metric("Systematic Protocol Bias (LT2)", f"{pab.lt2_bias:+.1f} W", f"vs Part A {pa.lt2_bias:+.1f} W")
        k3.metric("Random 95% Spread (LT2)", f"{pab.lt2_width95:.1f} W", f"SD = {pab.lt2_sd:.1f} W")
        k4.metric("Total Test-Related RMSE (LT2)", f"{pab.lt2_rmse:.1f} W", f"Try 1-min vs 6-min in sidebar!")

        render_methodological_disclaimer()

        render_export_buttons(
            lambda: plot_combined_test_mc_mpl(comb_mc),
            stem="fig_b3_combined_test_mc",
            key_prefix="exp_lac_b3",
        )

        render_references_expander(
            explanation_md=(
                "Combining **Part A** (lactate meter imprecision, ergometer accuracy, sampling jitter, and small-sample "
                "regression/cut-point variance) with **Part B** (domain-specific kinetics and intensity-dependent "
                "muscle-to-capillary efflux lag) decomposes total test-related error into two distinct components:\n\n"
                "1. **Systematic Protocol Bias:** Driven by step duration and efflux lag shifting the entire lactate "
                "curve horizontally relative to true LT1 and MLSS (try switching the sidebar step duration from 3 min "
                "to 1 min or 6 min to watch this bias jump dramatically).\n"
                "2. **Random Statistical & Sampling Spread:** Driven by analyzer noise, ergometer error, sampling-time "
                "interaction along non-flat within-step curves, and sparse-stage model selection.\n\n"
                "Crucially, this entire envelope arises **purely from the test itself**—before adding any real-world "
                "day-to-day biological variation (glycogen, hydration, sleep, or fatigue). Switching from piecewise "
                "regression to Dmax, modified Dmax, fixed 4 mmol/L, or log-log models does not eliminate either source."
            ),
            citations=[
                "Bonaventura, J. M., Sharpe, K., Knight, E., Fuller, K. L., Tanner, R. K., & Gore, C. J. (2015). Reliability and accuracy of six hand-held blood lactate analysers. *Journal of Sports Science & Medicine*, 14(1), 203–214.",
                "Foxdal, P., Sjödin, A., & Sjödin, B. (1996). Comparison of blood lactate concentrations obtained during incremental and constant intensity exercise. *International Journal of Sports Medicine*, 17(5), 360–365.",
                "Jamnick, N. A., Botella, J., Pyne, D. B., & Bishop, D. J. (2018). Manipulating graded exercise test variables affects the validity of the lactate threshold and $\\dot{V}O_{2\\text{peak}}$. *PLoS ONE*, 13(7), e0199794.",
                "Faude, O., Kindermann, W., & Meyer, T. (2009). Lactate threshold concepts: how valid are they? *Sports Medicine*, 39(6), 469–490.",
                "Jorfeldt, L., Juhlin-Dannfelt, A., & Karlsson, J. (1978). Lactate release in relation to tissue lactate in human skeletal muscle during exercise. *Journal of Applied Physiology*, 44(3), 350–352.",
                "Freund, H., Oyono-Enguelle, S., Heitz, A., Marbach, J., Ott, C., Zouloumian, P., & Lampert, E. (1986). Work rate-dependent lactate kinetics after exercise in humans. *Journal of Applied Physiology*, 61(3), 932–939.",
                "Freund, H., Oyono-Enguelle, S., Heitz, A., Marbach, J., Ott, C., & Gartner, M. (1989). Effect of exercise duration on lactate kinetics after short muscular exercise. *European Journal of Applied Physiology*, 58(5), 534–542.",
                "Hofmann, P., Pokan, R., von Duvillard, S. P., Seibert, F. J., Zweiker, R., & Schmid, P. (1997). Heart rate performance curve during incremental cycle ergometer exercise in healthy young male subjects. *Medicine & Science in Sports & Exercise*, 29(6), 762–768.",
                "Binder, R. K., Wonisch, M., Corra, U., Cohen-Solal, A., Vanhees, L., Saner, H., & Schmid, J. P. (2008). Methodological approach to the first and second lactate threshold in incremental cardiopulmonary exercise testing. *European Journal of Cardiovascular Prevention & Rehabilitation*, 15(6), 726–734.",
                "Cheng, B., Kuipers, H., Snyder, A. C., Keizer, H. A., Jeukendrup, A., & Hesselink, M. (1992). A new approach for the determination of ventilatory and lactate thresholds. *International Journal of Sports Medicine*, 13(7), 518–522.",
                "Bishop, D., Jenkins, D. G., & Mackinnon, L. T. (1998). The relationship between plasma lactate parameters, $W_{\\text{peak}}$ and 1-h cycling performance in women. *Medicine & Science in Sports & Exercise*, 30(8), 1270–1275.",
            ],
        )
