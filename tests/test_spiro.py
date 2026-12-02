"""Mathematical, physiological, signal-processing, and Monte Carlo verification suite for Module 2."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from core.plotting import save_figure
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
    plot_spiro_vt_detection_plotly,
    plot_spiro_vt_mc_mpl,
    plot_spiro_vt_mc_plotly,
)
from core.spiro_generator import (
    SPIRO_NOISE_PRESETS,
    SpiroAthleteProfile,
    SpiroNoiseModel,
    SpiroStepProtocol,
    compute_dead_space_fraction,
    compute_end_tidal_pressures,
    sharpness_to_smoothness,
    simulate_spiro_test,
)
from core.spiro_smoothing import apply_spiro_smoothing
from core.spiro_thresholds import (
    compare_smoothing_windows_on_thresholds,
    compute_fat_cho,
    detect_fatmax_all,
    detect_vt1_vslope,
    detect_vt2_ve_vco2,
    monte_carlo_spiro,
)


def test_spiro_v2_physiology_rest_kinetics_and_end_tidal() -> None:
    proto = SpiroStepProtocol()
    ath = SpiroAthleteProfile()
    noise = SPIRO_NOISE_PRESETS["Typical Lab CPET (Erratic Drift + Light Leaks)"]

    # Default v2 protocol: 60 s rest baseline + 12 steps (110 -> 440 W in 30 W / 3 min steps)
    assert proto.rest_baseline_s == pytest.approx(60.0)
    assert proto.n_steps == 12
    assert proto.step_powers[0] == pytest.approx(110.0)
    assert proto.step_powers[-1] == pytest.approx(440.0)

    # Multi-channel kinetics defaults (~35, ~45, ~50 s)
    assert ath.tau_o2_eff == pytest.approx(35.0)
    assert ath.tau_co2_eff == pytest.approx(45.0)
    assert ath.tau_ve_eff == pytest.approx(50.0)

    # Sharpness maps inversely to softplus width
    assert sharpness_to_smoothness(0.0) == pytest.approx(0.45)
    assert sharpness_to_smoothness(1.0) == pytest.approx(0.02)

    # Dead space fraction drops from ~0.34 at rest to ~0.18 at high exercise
    assert 0.32 <= compute_dead_space_fraction(22.0) <= 0.36
    assert 0.17 <= compute_dead_space_fraction(180.0) <= 0.19

    # True fat oxidation peaks below VT1 and vanishes at/above VT2
    fm_w, fm_g = ath.fatmax_true(110.0, 440.0)
    assert 170.0 <= fm_w <= 235.0
    assert fm_g > 20.0
    assert ath.fat_ss(360.0) == pytest.approx(0.0)
    assert ath.fat_ss(440.0) == pytest.approx(0.0)

    # Strong respiratory compensation above VT2 (VE climbing to ~195-210 L/min at 440 W)
    assert 190.0 <= ath.ve_ss(440.0) <= 215.0

    # End-tidal physiology: PetCO2 rises from rest -> isocapnic plateau -> drops sharply above VT2
    po_rest, pc_rest = ath.pet_ss(0.0)
    po_vt1, pc_vt1 = ath.pet_ss(240.0)
    po_iso, pc_iso = ath.pet_ss(300.0)
    po_max, pc_max = ath.pet_ss(440.0)
    assert pc_iso > pc_rest + 5.0
    assert 39.0 <= pc_vt1 <= 44.0
    assert pc_max < pc_iso - 8.0
    assert po_vt1 < po_rest - 5.0
    assert po_max > po_vt1 + 12.0

    # Reproducibility with explicit seed + rest baseline breaths present
    d1 = simulate_spiro_test(proto, ath, noise, seed=42)
    d2 = simulate_spiro_test(proto, ath, noise, seed=42)
    d3 = simulate_spiro_test(proto, ath, noise, seed=99)
    assert np.sum(d1.step_idx < 0) >= 15
    assert np.array_equal(d1.time_s, d2.time_s)
    assert np.array_equal(d1.vo2_obs, d2.vo2_obs)
    assert np.array_equal(d1.petco2_obs, d2.petco2_obs)
    n_cmp = min(d1.vo2_obs.size, d3.vo2_obs.size)
    assert not np.allclose(d1.vo2_obs[:n_cmp], d3.vo2_obs[:n_cmp])

    # No unphysical signal collapse at exhaustion & Fat stays cleanly at 0 g/h above VT2
    sm30 = apply_spiro_smoothing(d1, "trailing_ma", 30.0)
    final_step = sm30.step_idx == proto.n_steps - 1
    assert np.min(sm30.vo2[final_step]) > 4.0
    assert np.max(sm30.ve[final_step]) > 180.0
    high_steps = sm30.power_w >= 380.0
    assert float(np.max(sm30.fat_g_h[high_steps])) == pytest.approx(0.0)

    # Breathing frequency increases substantially from rest/low to max power
    low_breaths = np.sum(d1.step_idx == 0)
    high_breaths = np.sum(d1.step_idx == proto.n_steps - 1)
    assert high_breaths > low_breaths * 1.8


def test_stoichiometry_and_end_tidal_identities() -> None:
    fat, cho = compute_fat_cho(2.5, 2.1)
    assert fat == pytest.approx(60.0 * (1.695 * 2.5 - 1.701 * 2.1))
    assert cho == pytest.approx(60.0 * (4.210 * 2.1 - 2.962 * 2.5))

    po, pc = compute_end_tidal_pressures(3.0, 2.7, 75.0, pio2_mmhg=143.0)
    vd = compute_dead_space_fraction(75.0)
    va = 75.0 * (1.0 - vd)
    assert pc == pytest.approx(863.0 * 2.7 / va)
    assert po == pytest.approx(143.0 - 863.0 * 3.0 / va)


def test_smoothing_lag_autocorrelation_and_exco2() -> None:
    proto = SpiroStepProtocol()
    ath = SpiroAthleteProfile()
    noise = SPIRO_NOISE_PRESETS["Typical Lab CPET (Erratic Drift + Light Leaks)"]
    data = simulate_spiro_test(proto, ath, noise, seed=12)

    sm_raw = apply_spiro_smoothing(data, method="raw", window_s=0.0)
    sm_tr30 = apply_spiro_smoothing(data, method="trailing_ma", window_s=30.0)
    sm_ct30 = apply_spiro_smoothing(data, method="centered_ma", window_s=30.0)
    sm_sg30 = apply_spiro_smoothing(data, method="savgol", window_s=30.0, poly_order=2)

    assert sm_raw.diagnostics.lag_s == pytest.approx(0.0)
    assert 12.0 <= sm_tr30.diagnostics.lag_s <= 17.5
    assert sm_ct30.diagnostics.lag_s == pytest.approx(0.0, abs=0.5)
    assert sm_sg30.diagnostics.lag_s == pytest.approx(0.0, abs=0.5)

    assert sm_tr30.diagnostics.rho1 > 0.85
    assert sm_tr30.diagnostics.n_eff < sm_tr30.diagnostics.n_raw * 0.20
    assert sm_tr30.diagnostics.power_shift_w == pytest.approx(
        sm_tr30.diagnostics.lag_s * proto.ramp_rate_w_per_s, rel=1e-6
    )

    # ExCO2 identity: VCO2 * (RER - 1)
    assert np.allclose(sm_tr30.exco2, sm_tr30.vco2 * (sm_tr30.rer - 1.0))


def test_vt1_vt2_fit_windows_and_naive_vs_adjusted_ci() -> None:
    proto = SpiroStepProtocol()
    ath = SpiroAthleteProfile()
    noise = SPIRO_NOISE_PRESETS["Typical Lab CPET (Erratic Drift + Light Leaks)"]
    data = simulate_spiro_test(proto, ath, noise, seed=42)
    sm30 = apply_spiro_smoothing(data, method="trailing_ma", window_s=30.0)

    vt1 = detect_vt1_vslope(sm30)
    vt2 = detect_vt2_ve_vco2(sm30, vt1_result=vt1)
    assert vt1.valid and vt2.valid

    # Fit-window masks partition cleanly (disjoint Seg 1 & Seg 2 == active window; rest excluded)
    assert np.array_equal(vt1.seg1_mask | vt1.seg2_mask, vt1.in_window_mask)
    assert not np.any(vt1.seg1_mask & vt1.seg2_mask)
    assert not np.any(vt1.in_window_mask[sm30.step_idx < 0])
    assert np.array_equal(vt2.seg1_mask | vt2.seg2_mask, vt2.in_window_mask)
    assert not np.any(vt2.seg1_mask & vt2.seg2_mask)

    # Full 2x2 covariance propagation: Naive CI is falsely narrow vs. N_eff Adjusted CI
    assert vt1.cov1_naive is not None and vt1.cov1_naive.shape == (2, 2)
    assert vt1.cov2_adj is not None and vt1.cov2_adj.shape == (2, 2)
    assert vt1.dof_adj < vt1.dof_naive
    assert vt1.ci_adj_width_w > 2.5 * vt1.ci_naive_width_w
    assert vt1.ci_inflation_ratio > 2.5

    assert vt2.dof_adj < vt2.dof_naive
    assert vt2.ci_adj_width_w > 2.5 * vt2.ci_naive_width_w
    assert vt2.ci_inflation_ratio > 2.5

    # Explicit user fit-window override works and shifts VT1 when RC tail is included
    vt1_wide = detect_vt1_vslope(sm30, vo2_min=1.5, vo2_max=4.95)
    assert vt1_wide.valid
    assert vt1_wide.n_fit > vt1.n_fit
    assert vt1_wide.power_w != pytest.approx(vt1.power_w, abs=1.0)


def test_vt1_vt2_fatmax_recover_truth_on_clean_sharp_test() -> None:
    proto = SpiroStepProtocol(start_power_w=110.0, step_increment_w=30.0, step_duration_s=180.0, max_power_w=440.0, rest_baseline_s=60.0)
    ath = SpiroAthleteProfile(vt1_true_w=240.0, vt2_true_w=330.0, baseline_rer=0.86, sharpness=0.95, tau_kin_s=0.0)
    clean = SPIRO_NOISE_PRESETS["Clean (No Disturbances)"]
    data = simulate_spiro_test(proto, ath, clean, seed=7)
    sm = apply_spiro_smoothing(data, method="raw", window_s=0.0)

    vt1 = detect_vt1_vslope(sm)
    vt2 = detect_vt2_ve_vco2(sm, vt1_result=vt1)
    fm = detect_fatmax_all(data, sm, poly_order=3)

    assert vt1.valid and vt2.valid
    assert abs(vt1.power_w - ath.vt1_true_w) < 12.0
    assert abs(vt2.power_w - ath.vt2_true_w) < 12.0
    assert 21.0 <= vt2.slope1 <= 26.0
    assert 52.0 <= vt2.slope2 <= 66.0
    assert fm.valid_poly and fm.valid_step_end and fm.valid_smoothed
    assert abs(fm.step_end_peak_w - data.fatmax_true_w) < 20.0

    # Smooth physiological fat arch (sharpness=0.25)
    ath_smooth = SpiroAthleteProfile(vt1_true_w=240.0, vt2_true_w=330.0, baseline_rer=0.86, sharpness=0.25, tau_kin_s=0.0)
    data_sm = simulate_spiro_test(proto, ath_smooth, clean, seed=7)
    fm_sm = detect_fatmax_all(data_sm, apply_spiro_smoothing(data_sm, "raw", 0.0), poly_order=3)
    assert abs(fm_sm.poly_peak_w - data_sm.fatmax_true_w) < 20.0


def test_co2_calibration_bias_shifts_fatmax_dramatically() -> None:
    proto = SpiroStepProtocol()
    ath = SpiroAthleteProfile(sharpness=0.25)
    n_neg = SpiroNoiseModel(sigma_bbb_shared=0.0, sigma_bbb_gas=0.0, drift_amp=0.0, drift_gas_amp=0.0, leak_rate_per_min=0.0, co2_bias_pct=-2.0, sigma_pet_mmhg=0.0)
    n_pos = SpiroNoiseModel(sigma_bbb_shared=0.0, sigma_bbb_gas=0.0, drift_amp=0.0, drift_gas_amp=0.0, leak_rate_per_min=0.0, co2_bias_pct=+2.0, sigma_pet_mmhg=0.0)

    d_neg = simulate_spiro_test(proto, ath, n_neg, seed=42)
    d_pos = simulate_spiro_test(proto, ath, n_pos, seed=42)
    fm_neg = detect_fatmax_all(d_neg, apply_spiro_smoothing(d_neg, "centered_ma", 20.0), poly_order=3)
    fm_pos = detect_fatmax_all(d_pos, apply_spiro_smoothing(d_pos, "centered_ma", 20.0), poly_order=3)

    assert fm_neg.poly_peak_g_h > fm_pos.poly_peak_g_h + 8.0
    assert fm_neg.poly_peak_w > fm_pos.poly_peak_w + 5.0


def test_spiro_monte_carlo_reproducibility_and_smoothing_comparison() -> None:
    proto = SpiroStepProtocol()
    ath = SpiroAthleteProfile()
    noise = SPIRO_NOISE_PRESETS["Typical Lab CPET (Erratic Drift + Light Leaks)"]

    mc1 = monte_carlo_spiro(proto, ath, noise, smoothing_method="trailing_ma", window_s=30.0, n_sim=25, seed=101)
    mc2 = monte_carlo_spiro(proto, ath, noise, smoothing_method="trailing_ma", window_s=30.0, n_sim=25, seed=101)

    assert np.array_equal(mc1.vt1.samples_w, mc2.vt1.samples_w)
    assert np.array_equal(mc1.vt2.samples_w, mc2.vt2.samples_w)
    assert mc1.vt1.n_valid + mc1.vt1.n_failed == 25
    assert mc1.vt2.n_valid + mc1.vt2.n_failed == 25
    assert mc1.vt1.n_valid >= 20
    assert mc1.vt2.n_valid >= 20

    d = simulate_spiro_test(proto, ath, noise, seed=42)
    rows = compare_smoothing_windows_on_thresholds(d)
    assert len(rows) == 7
    assert "VT1 Naive CI (W)" in rows[0] and "VT1 Adj CI (W)" in rows[0]


def test_spiro_plotting_and_export_smoke(tmp_path: Path) -> None:
    proto = SpiroStepProtocol()
    ath = SpiroAthleteProfile()
    noise = SPIRO_NOISE_PRESETS["Typical Lab CPET (Erratic Drift + Light Leaks)"]
    data = simulate_spiro_test(proto, ath, noise, seed=42)
    sm10 = apply_spiro_smoothing(data, "trailing_ma", 10.0)
    sm30 = apply_spiro_smoothing(data, "trailing_ma", 30.0)
    sm_ct = apply_spiro_smoothing(data, "centered_ma", 30.0)
    vt1 = detect_vt1_vslope(sm30)
    vt2 = detect_vt2_ve_vco2(sm30, vt1_result=vt1)
    fm = detect_fatmax_all(data, sm30, poly_order=3)
    mc = monte_carlo_spiro(proto, ath, noise, n_sim=15, seed=42)

    assert plot_spiro_clean_plotly(data) is not None
    assert plot_spiro_disturbances_plotly(data) is not None
    assert plot_spiro_smoothing_lab_plotly(data, [sm10, sm30, sm_ct], signal_key="petco2") is not None
    assert plot_spiro_vt1_report_plotly(data, sm30, vt1) is not None
    assert plot_spiro_vt2_report_plotly(data, sm30, vt2) is not None
    assert plot_spiro_vt_detection_plotly(data, sm30, vt1, vt2) is not None
    assert plot_spiro_vt_mc_plotly(mc) is not None
    assert plot_spiro_fatmax_plotly(data, sm30, fm) is not None
    assert plot_spiro_fatmax_mc_plotly(mc) is not None

    for stem, fig in [
        ("spiro_clean", plot_spiro_clean_mpl(data)),
        ("spiro_dist", plot_spiro_disturbances_mpl(data)),
        ("spiro_smooth", plot_spiro_smoothing_lab_mpl(data, [sm10, sm30, sm_ct])),
        ("spiro_vt1_report", plot_spiro_vt1_report_mpl(data, sm30, vt1)),
        ("spiro_vt2_report", plot_spiro_vt2_report_mpl(data, sm30, vt2)),
        ("spiro_vtmc", plot_spiro_vt_mc_mpl(mc)),
        ("spiro_fatmax", plot_spiro_fatmax_mpl(data, sm30, fm, mc=mc)),
        ("spiro_bias", plot_spiro_fatmax_bias_mpl(data, data, data, sm30, sm30, sm30, fm, fm, fm)),
    ]:
        saved = save_figure(fig, tmp_path, stem, formats=("png", "pdf"), dpi=120)
        plt.close(fig)
        assert saved["png"].exists() and saved["pdf"].exists()
