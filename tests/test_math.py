"""Mathematical & statistical verification suite for Module 1 (Lactate Step-Test Explorer).

Verifies all non-negotiable invariants from GEMINI.md:
1. Full 2x2 covariance propagation (bands + intersection via analytical vs numerical Jacobian).
2. Numerical conditioning (shared x0 shift & shift-invariance).
3. scipy.odr covariance scaling relationship (cov_beta, res_var, sd_beta) & WLS convergence.
4. Honest small-sample intervals (Student-t, Welch-Satterthwaite effective dof, 1sigma vs 95ci).
5. Graceful degenerate-draw accounting in Monte Carlo & exact calibration on linear ground truth.
6. Generator analytical properties, LT1 criteria accuracy, reproducibility, and figure export.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*scipy\\.odr.*")
    from scipy import odr

from core.fitting import (
    find_best_split,
    fit_piecewise_linear,
    fit_piecewise_ranges,
    fit_single_line,
    line_prediction_variance,
    run_lt2_monte_carlo,
    sweep_all_splits,
    welch_satterthwaite_dof,
)
from core.generator import (
    ATHLETE_PRESETS,
    NOISE_PRESETS,
    AthleteProfile,
    NoiseModel,
    StepProtocol,
    simulate_step_test,
)
from core.lt1 import detect_all_lt1, detect_lt1, run_lt1_monte_carlo, true_lt1_references
from core.plotting import (
    plot_interval_comparison_mpl,
    plot_lt1_combined_mpl,
    plot_lt2_monte_carlo_mpl,
    plot_piecewise_fit_mpl,
    plot_split_sensitivity_mpl,
    plot_step_test_mpl,
    save_figure,
)


# ---------------------------------------------------------------------------
# 1. Generator & Curve Analytical Properties
# ---------------------------------------------------------------------------


def test_athlete_curve_derivative_and_minimum() -> None:
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    powers = np.linspace(100.0, 380.0, 20)
    eps = 1e-6
    num_deriv = (athlete.true_lactate(powers + eps) - athlete.true_lactate(powers - eps)) / (2.0 * eps)
    ana_deriv = athlete.true_derivative(powers)
    assert np.allclose(ana_deriv, num_deriv, rtol=1e-7, atol=1e-8)

    p_min, l_min = athlete.true_minimum(p_min=80.0, p_max=400.0)
    assert 100.0 < p_min < 220.0
    assert abs(athlete.true_derivative(p_min)) < 1e-10
    # Verify initial dip actually drops below starting power lactate
    assert l_min < athlete.true_lactate(100.0)

    # Zero dip amplitude -> minimum at left boundary
    no_dip = AthleteProfile(dip_amplitude=0.0)
    p_min_nd, l_min_nd = no_dip.true_minimum(p_min=100.0, p_max=400.0)
    assert p_min_nd == pytest.approx(100.0)
    assert l_min_nd == pytest.approx(no_dip.true_lactate(100.0))


def test_true_power_at_lactate_inversion() -> None:
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    for target in [1.2, 2.0, 4.0, 6.5]:
        p = athlete.true_power_at_lactate(target, p_min=100.0, p_max=400.0)
        assert p is not None
        assert athlete.true_lactate(p) == pytest.approx(target, abs=1e-9)


def test_simulation_reproducibility_and_noise_quadrature() -> None:
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10)
    noise = NoiseModel(power_abs_sd=3.0, power_rel_cv=0.02, lac_abs_sd=0.15, lac_rel_cv=0.05)

    d1 = simulate_step_test(athlete, protocol, noise, seed=12345)
    d2 = simulate_step_test(athlete, protocol, noise, seed=12345)
    d3 = simulate_step_test(athlete, protocol, noise, seed=99999)

    assert np.array_equal(d1.power_obs, d2.power_obs)
    assert np.array_equal(d1.lac_obs, d2.lac_obs)
    assert not np.allclose(d1.lac_obs, d3.lac_obs)

    assert noise.power_sd(200.0) == pytest.approx(np.hypot(3.0, 4.0))
    assert noise.lactate_sd(4.0) == pytest.approx(np.hypot(0.15, 0.20))


# ---------------------------------------------------------------------------
# 2. scipy.odr Covariance Scaling & WLS Convergence (Invariant 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("noise_scale", [0.2, 3.5])
def test_scipy_odr_cov_beta_res_var_sd_beta_relationship(noise_scale: float) -> None:
    """Explicitly verify scipy.odr.Output: sd_beta == sqrt(diag(cov_beta * res_var))."""
    rng = np.random.default_rng(7)
    u = np.array([-40.0, -20.0, 0.0, 20.0, 40.0])
    sx = np.full(5, 2.0)
    sy = np.full(5, 0.2)
    y = 0.02 * u + 1.5 + noise_scale * rng.normal(0.0, sy)

    out = odr.ODR(
        odr.RealData(u, y, sx=sx, sy=sy),
        odr.Model(lambda B, x: B[0] * x + B[1]),
        beta0=[0.02, 1.5],
    ).run()

    expected_sd = np.sqrt(np.diag(out.cov_beta * out.res_var))
    assert np.allclose(out.sd_beta, expected_sd, rtol=1e-10)
    if noise_scale < 1.0:
        assert out.res_var < 1.0
    else:
        assert out.res_var > 1.0


def test_covariance_scaling_modes_prevent_shrinkage_and_capture_lack_of_fit() -> None:
    x = np.array([100.0, 130.0, 160.0, 190.0, 220.0])
    sx = np.full(5, 3.0)
    sy = np.full(5, 0.20)
    x0 = float(np.mean(x))

    # Case A: Nearly exact line ("lucky draw") -> res_var < 1.0
    y_lucky = 0.005 * (x - x0) + 1.1 + np.array([0.01, -0.01, 0.0, 0.01, -0.01])
    fit_lof_lucky = fit_single_line(x, y_lucky, sx, sy, x0, method="odr", cov_mode="lack_of_fit")
    fit_meas_lucky = fit_single_line(x, y_lucky, sx, sy, x0, method="odr", cov_mode="measurement")
    assert fit_lof_lucky.res_var < 1.0
    assert fit_lof_lucky.cov_scale_factor == pytest.approx(1.0)
    assert np.allclose(fit_lof_lucky.cov_scaled, fit_lof_lucky.cov_raw)
    assert np.allclose(fit_lof_lucky.cov_scaled, fit_meas_lucky.cov_scaled)
    # Naive scipy sd_beta would have shrunk below measurement uncertainty!
    assert fit_lof_lucky.sd_beta_odr is not None
    assert np.all(fit_lof_lucky.sd_beta_odr < np.sqrt(np.diag(fit_lof_lucky.cov_scaled)))

    # Case B: Strong curvature (lack of fit) -> res_var > 1.0
    y_curved = 1.0 + 0.0005 * (x - 100.0) ** 2
    fit_lof_curv = fit_single_line(x, y_curved, sx, sy, x0, method="odr", cov_mode="lack_of_fit")
    fit_meas_curv = fit_single_line(x, y_curved, sx, sy, x0, method="odr", cov_mode="measurement")
    assert fit_lof_curv.res_var > 1.0
    assert fit_lof_curv.cov_scale_factor == pytest.approx(fit_lof_curv.res_var)
    assert np.allclose(fit_lof_curv.cov_scaled, fit_lof_curv.cov_raw * fit_lof_curv.res_var)
    assert fit_meas_curv.cov_scale_factor == pytest.approx(1.0)
    assert np.allclose(fit_meas_curv.cov_scaled, fit_meas_curv.cov_raw)


def test_odr_converges_to_exact_wls_when_sx_vanishes() -> None:
    x = np.array([100.0, 130.0, 160.0, 190.0, 220.0])
    y = np.array([1.15, 1.02, 1.05, 1.28, 1.65])
    sy = np.array([0.16, 0.15, 0.15, 0.17, 0.19])
    sx_tiny = np.full(5, 1e-8)
    x0 = float(np.mean(x))

    f_odr = fit_single_line(x, y, sx_tiny, sy, x0, method="odr", cov_mode="lack_of_fit")
    f_wls = fit_single_line(x, y, sx_tiny, sy, x0, method="wls", cov_mode="lack_of_fit")

    assert f_odr.slope == pytest.approx(f_wls.slope, rel=1e-6)
    assert f_odr.intercept_shifted == pytest.approx(f_wls.intercept_shifted, rel=1e-6)
    assert f_odr.res_var == pytest.approx(f_wls.res_var, rel=1e-5)
    assert f_odr.sum_square == pytest.approx(f_wls.sum_square, rel=1e-5)
    assert np.allclose(f_odr.cov_raw, f_wls.cov_raw, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Full Covariance Propagation & Numerical Conditioning (Invariants 1 & 2)
# ---------------------------------------------------------------------------


def test_line_prediction_variance_includes_cross_covariance() -> None:
    cov = np.array([[0.04, -0.12], [-0.12, 0.64]])
    u = 5.0
    g = np.array([u, 1.0])
    exact = float(g @ cov @ g)
    naive_diag_only = (u ** 2) * cov[0, 0] + cov[1, 1]

    computed = line_prediction_variance(u, cov)
    assert computed == pytest.approx(exact, rel=1e-12)
    assert not np.isclose(computed, naive_diag_only)


@pytest.mark.parametrize("method", ["odr", "wls"])
@pytest.mark.parametrize("cov_mode", ["lack_of_fit", "measurement"])
def test_intersection_delta_method_matches_numerical_jacobian(method: str, cov_mode: str) -> None:
    """Verify analytical Delta-Method SE(x*) and SE(y*) match finite-difference Jacobians."""
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10)
    noise = NOISE_PRESETS["Standard Field / Handheld Analyzer"]
    data = simulate_step_test(athlete, protocol, noise, seed=42)

    fit = fit_piecewise_linear(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        split_idx=6,
        method=method,  # type: ignore[arg-type]
        cov_mode=cov_mode,  # type: ignore[arg-type]
    )
    assert fit.valid

    theta = np.array([
        fit.line1.slope,
        fit.line1.intercept_shifted,
        fit.line2.slope,
        fit.line2.intercept_shifted,
    ])
    cov_block = np.zeros((4, 4))
    cov_block[:2, :2] = fit.line1.cov_scaled
    cov_block[2:, 2:] = fit.line2.cov_scaled

    def x_star_fn(th: np.ndarray) -> float:
        m1, b1, m2, b2 = th
        return fit.x0 + (b1 - b2) / (m2 - m1)

    def y_star_fn(th: np.ndarray) -> float:
        m1, b1, m2, b2 = th
        u = (b1 - b2) / (m2 - m1)
        return m1 * u + b1

    eps = 1e-7
    grad_x = np.zeros(4)
    grad_y = np.zeros(4)
    for j in range(4):
        step = np.zeros(4)
        step[j] = eps
        grad_x[j] = (x_star_fn(theta + step) - x_star_fn(theta - step)) / (2.0 * eps)
        grad_y[j] = (y_star_fn(theta + step) - y_star_fn(theta - step)) / (2.0 * eps)

    se_x_num = float(np.sqrt(grad_x @ cov_block @ grad_x))
    se_y_num = float(np.sqrt(grad_y @ cov_block @ grad_y))

    assert fit.se_x_star == pytest.approx(se_x_num, rel=1e-7)
    assert fit.se_y_star == pytest.approx(se_y_num, rel=1e-7)


def test_shared_x0_conditioning_and_shift_invariance() -> None:
    """Adding a large constant offset to power must leave shifted intersection & uncertainties invariant."""
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10)
    noise = NOISE_PRESETS["Standard Field / Handheld Analyzer"]
    data = simulate_step_test(athlete, protocol, noise, seed=101)

    offset = 10_000.0
    fit_orig = fit_piecewise_linear(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd, split_idx=6)
    fit_shift = fit_piecewise_linear(
        data.power_obs + offset, data.lac_obs, data.power_sd, data.lac_sd, split_idx=6
    )

    assert fit_orig.x0 == pytest.approx(float(np.mean(data.power_obs)))
    assert fit_orig.line1.x0 == fit_orig.line2.x0 == fit_orig.x0
    assert fit_shift.x0 == pytest.approx(fit_orig.x0 + offset)
    assert fit_shift.x_star - offset == pytest.approx(fit_orig.x_star, rel=1e-8)
    assert fit_shift.y_star == pytest.approx(fit_orig.y_star, rel=1e-8)
    assert fit_shift.se_x_star == pytest.approx(fit_orig.se_x_star, rel=1e-8)
    assert fit_shift.dof_eff == pytest.approx(fit_orig.dof_eff, rel=1e-8)
    assert fit_shift.ci_half_width == pytest.approx(fit_orig.ci_half_width, rel=1e-8)


# ---------------------------------------------------------------------------
# 4. Small-Sample Student-t & Welch-Satterthwaite (Invariant 4)
# ---------------------------------------------------------------------------


def test_welch_satterthwaite_properties_and_interval_modes() -> None:
    # Equal variance & equal dof -> 2 * dof
    assert welch_satterthwaite_dof(4.0, 3.0, 4.0, 3.0) == pytest.approx(6.0)
    # Single dominant variance -> approaches that component's dof
    assert welch_satterthwaite_dof(100.0, 1.0, 1e-6, 10.0) == pytest.approx(1.0, rel=1e-6)
    # General bounds: min(dof1, dof2) <= dof_eff <= dof1 + dof2
    dof_eff = welch_satterthwaite_dof(3.5, 2.0, 1.2, 5.0)
    assert 2.0 <= dof_eff <= 7.0

    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10)
    noise = NOISE_PRESETS["Standard Field / Handheld Analyzer"]
    data = simulate_step_test(athlete, protocol, noise, seed=17)

    # Split at k=7 leaves only 3 points in Line 2 -> dof2 = 1!
    fit_1s = fit_piecewise_linear(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd, split_idx=7, interval_mode="1sigma")
    fit_95 = fit_piecewise_linear(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd, split_idx=7, interval_mode="95ci")

    assert fit_1s.t_crit == pytest.approx(1.0)
    assert fit_1s.ci_half_width == pytest.approx(fit_1s.se_x_star)

    expected_t = float(stats.t.ppf(0.975, df=fit_95.dof_eff))
    assert fit_95.t_crit == pytest.approx(expected_t, rel=1e-12)
    assert fit_95.t_crit > 1.96
    assert fit_95.ci_half_width == pytest.approx(expected_t * fit_95.se_x_star)
    assert fit_95.ci_width > 2.0 * fit_1s.ci_width


# ---------------------------------------------------------------------------
# 5. Exact Monte Carlo Calibration on True Piecewise-Linear Ground Truth
# ---------------------------------------------------------------------------


def test_delta_method_calibrated_against_monte_carlo_on_true_piecewise_linear() -> None:
    """On a genuine two-line DGP with known x & y Gaussian noise, analytical SE must match MC SD."""
    rng = np.random.default_rng(2026)
    x_true = np.array([100.0, 130.0, 160.0, 190.0, 220.0, 280.0, 310.0, 340.0, 370.0, 400.0])
    # Exact intersection at x* = 250 W, y* = 2.0 mmol/L
    m1_true, b1_true = 0.005, 2.0 - 0.005 * 250.0
    m2_true, b2_true = 0.055, 2.0 - 0.055 * 250.0
    y_true = np.where(x_true < 250.0, m1_true * x_true + b1_true, m2_true * x_true + b2_true)

    sx = np.full_like(x_true, 2.5)
    sy = np.full_like(y_true, 0.12)

    n_sim = 600
    x_stars = []
    ana_ses = []
    covered_95 = 0

    for _ in range(n_sim):
        x_obs = x_true + rng.normal(0.0, sx)
        y_obs = y_true + rng.normal(0.0, sy)
        res = fit_piecewise_linear(
            x_obs,
            y_obs,
            sx,
            sy,
            split_idx=5,
            method="odr",
            cov_mode="measurement",
            interval_mode="95ci",
        )
        assert res.valid
        x_stars.append(res.x_star)
        ana_ses.append(res.se_x_star)
        if res.ci_low <= 250.0 <= res.ci_high:
            covered_95 += 1

    mc_mean = float(np.mean(x_stars))
    mc_sd = float(np.std(x_stars, ddof=1))
    med_se = float(np.median(ana_ses))
    coverage = covered_95 / n_sim

    assert abs(mc_mean - 250.0) < 1.5
    assert abs(mc_sd - med_se) / med_se < 0.12
    assert coverage >= 0.93


# ---------------------------------------------------------------------------
# 6. Auto-Cut & Degenerate Edge-Case Handling (Invariant 5)
# ---------------------------------------------------------------------------


def test_auto_cut_recovers_exact_split_on_noiseless_piecewise_data() -> None:
    x = np.linspace(100.0, 370.0, 10)
    # Kink between index 5 (250 W) and index 6 (280 W) -> split_idx = 6
    y = np.where(x <= 265.0, 1.0 + 0.004 * (x - 100.0), 1.66 + 0.055 * (x - 265.0))
    sx = np.full_like(x, 2.0)
    sy = np.full_like(y, 0.10)

    best = find_best_split(x, y, sx, sy, method="odr")
    assert best.valid
    assert best.split_idx == 6
    assert best.x_star == pytest.approx(265.0, abs=1e-4)
    assert best.total_sum_square < 1e-10

    all_splits = sweep_all_splits(x, y, sx, sy, method="odr")
    assert len(all_splits) == 5  # splits 3, 4, 5, 6, 7 for n=10, min_points=3


def test_degenerate_slope_and_out_of_range_detection() -> None:
    x = np.linspace(100.0, 370.0, 10)
    sx = np.full_like(x, 2.0)
    sy = np.full_like(x, 0.15)

    # Inverted kink (m1 > m2) -> degenerate_slope
    y_inv = np.where(x < 250.0, 1.0 + 0.04 * (x - 100.0), 7.0 + 0.002 * (x - 250.0))
    res_slope = fit_piecewise_linear(x, y_inv, sx, sy, split_idx=5)
    assert not res_slope.valid
    assert res_slope.status == "degenerate_slope"

    # Nearly parallel lines intersecting far outside [100, 370] -> degenerate_out_of_range
    y_far = np.where(x < 250.0, 1.0 + 0.010 * (x - 100.0), 1.0 + 0.011 * (x - 100.0) - 5.0)
    res_range = fit_piecewise_linear(x, y_far, sx, sy, split_idx=5)
    assert not res_range.valid
    assert res_range.status == "degenerate_out_of_range"


def test_lt2_monte_carlo_counts_degenerate_draws_and_is_reproducible() -> None:
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10)

    # Extreme noise guarantees some degenerate draws without crashing
    extreme_noise = NoiseModel(power_abs_sd=10.0, power_rel_cv=0.04, lac_abs_sd=1.8, lac_rel_cv=0.35)
    mc1 = run_lt2_monte_carlo(athlete, protocol, extreme_noise, n_sim=120, seed=55, split_mode="fixed", split_idx=6)
    mc2 = run_lt2_monte_carlo(athlete, protocol, extreme_noise, n_sim=120, seed=55, split_mode="fixed", split_idx=6)

    assert mc1.n_valid + mc1.n_degenerate_total == mc1.n_total == 120
    assert mc1.n_degenerate_total == (
        mc1.n_degenerate_slope + mc1.n_degenerate_out_of_range + mc1.n_degenerate_fit_error
    )
    assert mc1.n_degenerate_total > 0
    assert np.array_equal(mc1.lt2_powers, mc2.lt2_powers)

    # Auto-cut mode under realistic noise
    std_noise = NOISE_PRESETS["Standard Field / Handheld Analyzer"]
    mc_auto = run_lt2_monte_carlo(athlete, protocol, std_noise, n_sim=80, seed=77, split_mode="auto")
    assert mc_auto.n_valid + mc_auto.n_degenerate_total == 80
    assert mc_auto.n_valid > 60
    assert sum(mc_auto.split_counts.values()) == mc_auto.n_valid


# ---------------------------------------------------------------------------
# 7. LT1 Criteria Accuracy, Initial Dip Bias, & Monte Carlo Stability
# ---------------------------------------------------------------------------


def test_lt1_criteria_and_initial_dip_bias() -> None:
    # Exact synthetic stages with clear initial dip: 1.3 -> 0.9 -> 1.0 -> 1.4 -> 2.0 -> 3.0
    powers = np.array([100.0, 130.0, 160.0, 190.0, 220.0, 250.0])
    lacs = np.array([1.3, 0.9, 1.0, 1.4, 2.0, 3.0])

    ests = detect_all_lt1(powers, lacs)
    # baseline + 0.5 = 1.8 -> linear interp between (190, 1.4) and (220, 2.0): 190 + (0.4/0.6)*30 = 210 W
    assert ests["baseline_plus_0.5"].power == pytest.approx(210.0)
    # min + 0.5 = 0.9 + 0.5 = 1.4 -> exact hit at 190 W
    assert ests["min_plus_0.5"].power == pytest.approx(190.0)
    # fixed 2.0 -> exact hit at 220 W
    assert ests["fixed_2.0"].power == pytest.approx(220.0)
    # first rise >= 0.4 after min (idx=1, 0.9): diffs[1]=0.1, diffs[2]=0.4 -> stage index 2 -> 160 W
    assert ests["first_rise_0.4"].power == pytest.approx(160.0)

    # Verify initial dip systematically biases baseline+0.5 above min+0.5 on smooth athlete curve
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10)
    refs = true_lt1_references(athlete, protocol)
    assert refs["baseline_plus_0.5"]["true_continuous"] > refs["min_plus_0.5"]["true_continuous"]

    # Monte Carlo reproducibility & accounting
    noise = NOISE_PRESETS["Standard Field / Handheld Analyzer"]
    mc_a = run_lt1_monte_carlo(athlete, protocol, noise, n_sim=150, seed=42)
    mc_b = run_lt1_monte_carlo(athlete, protocol, noise, n_sim=150, seed=42)
    for m, st_a in mc_a.results.items():
        st_b = mc_b.results[m]
        assert st_a.n_valid + st_a.n_failed == 150
        assert np.array_equal(st_a.samples, st_b.samples)
        assert st_a.width_95 > 0.0


# ---------------------------------------------------------------------------
# 8. Publication-Ready Plotting & Vector Export Smoke Test
# ---------------------------------------------------------------------------


def test_matplotlib_figures_and_vector_export(tmp_path: Path) -> None:
    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10)
    noise = NOISE_PRESETS["Standard Field / Handheld Analyzer"]
    data = simulate_step_test(athlete, protocol, noise, seed=42)

    fig1 = plot_step_test_mpl(data, athlete, protocol)
    saved = save_figure(fig1, tmp_path, "test_step", formats=("png", "pdf", "svg"), dpi=150)
    plt.close(fig1)
    for fmt in ("png", "pdf", "svg"):
        assert saved[fmt].exists() and saved[fmt].stat().st_size > 1000

    ests = detect_all_lt1(data.power_obs, data.lac_obs)
    mc_lt1 = run_lt1_monte_carlo(athlete, protocol, noise, n_sim=50, seed=42)
    fig2 = plot_lt1_combined_mpl(data, athlete, protocol, ests, mc_lt1)
    plt.close(fig2)

    splits = sweep_all_splits(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd)
    best = find_best_split(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd)
    fig3 = plot_piecewise_fit_mpl(data, best, athlete=athlete)
    plt.close(fig3)

    f_1s = fit_piecewise_linear(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd, split_idx=best.split_idx, cov_mode="measurement", interval_mode="1sigma")
    f_95m = fit_piecewise_linear(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd, split_idx=best.split_idx, cov_mode="measurement", interval_mode="95ci")
    fig_cmp = plot_interval_comparison_mpl(data, f_1s, f_95m, best, athlete=athlete)
    plt.close(fig_cmp)

    fig4 = plot_split_sensitivity_mpl(splits, best.split_idx, data.power_obs)
    plt.close(fig4)

    mc_fix = run_lt2_monte_carlo(athlete, protocol, noise, n_sim=40, seed=42, split_mode="fixed", split_idx=best.split_idx)
    mc_auto = run_lt2_monte_carlo(athlete, protocol, noise, n_sim=40, seed=42, split_mode="auto")
    fig5 = plot_lt2_monte_carlo_mpl(mc_fix, mc_auto, single_fit=best)
    plt.close(fig5)


def test_time_protocol_device_spec_and_custom_ranges() -> None:
    proto = StepProtocol.from_power_range(110.0, 440.0, 30.0, 180.0)
    assert proto.n_steps == 12
    assert proto.step_duration_s == pytest.approx(180.0)
    assert proto.total_duration_min == pytest.approx(36.0)
    # Exact affine round-trip between Power and Time
    t_mapped = proto.power_to_time_s(proto.powers)
    assert np.allclose(t_mapped, proto.stage_end_times_s)
    assert np.allclose(proto.time_s_to_power(t_mapped), proto.powers)

    t_stair, p_stair = proto.staircase_trace()
    assert len(t_stair) == 2 * proto.n_steps
    assert p_stair[0] == 110.0 and p_stair[-1] == 440.0

    # Physical device error spec (Bonaventura meter + Lode/Cyclus2 ergometer + timing jitter)
    dev_noise = NoiseModel.from_device_spec(
        lac_abs_sd=0.15, lac_rel_cv=0.035, ergometer_error_pct=2.0, time_sd_s=5.0
    )
    assert dev_noise.power_sd(80.0) == pytest.approx(2.0)   # ±2 W below 100 W
    assert dev_noise.power_sd(100.0) == pytest.approx(2.0)
    assert dev_noise.power_sd(300.0) == pytest.approx(6.0)  # ±2% above 100 W
    assert dev_noise.lactate_sd(4.0) == pytest.approx(np.hypot(0.15, 0.14))

    athlete = ATHLETE_PRESETS["Competitive Cyclist (MLSS ~320 W)"]
    data = simulate_step_test(athlete, proto, dev_noise, seed=42)
    assert data.time_obs_s is not None and data.power_actual is not None

    # fit_piecewise_ranges matches fit_piecewise_linear identically for contiguous split
    f_lin = fit_piecewise_linear(data.power_obs, data.lac_obs, data.power_sd, data.lac_sd, split_idx=7)
    f_rng = fit_piecewise_ranges(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd, line1_range=(0, 7), line2_range=(7, 12)
    )
    assert f_rng.x_star == pytest.approx(f_lin.x_star, rel=1e-12)
    assert f_rng.se_x_star == pytest.approx(f_lin.se_x_star, rel=1e-12)
