"""Mathematical & statistical verification suite for Module 0 (Foundations)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

from core.foundations import (
    estimate_mean_ci,
    fit_ols_line,
    repeat_mean_experiments,
    simulate_exponential_window_fit,
    simulate_linear_fit,
    simulate_mean_experiment,
    simulate_repeated_line_fits,
    student_t_reference_table,
    true_exponential_curve,
)
from core.plotting import save_figure
from core.plotting_foundations import (
    plot_exponential_curvature_mpl,
    plot_exponential_curvature_plotly,
    plot_extrapolation_curvature_mpl,
    plot_linear_fit_mpl,
    plot_linear_fit_plotly,
    plot_mean_caterpillar_mpl,
    plot_mean_caterpillar_plotly,
    plot_mean_single_plotly,
    plot_sample_size_comparison_mpl,
)


def test_mean_estimate_exact_student_t_formula() -> None:
    samples = np.array([1.8, 2.1, 2.3, 1.9])
    est = estimate_mean_ci(samples, mu_true=2.0, sigma_true=0.2, conf_level=0.95)
    expected_mean = float(np.mean(samples))
    expected_sd = float(np.std(samples, ddof=1))
    expected_se = expected_sd / np.sqrt(4)
    expected_t = float(stats.t.ppf(0.975, df=3))
    expected_half = expected_t * expected_se

    assert est.n == 4
    assert est.dof == 3
    assert est.sample_mean == pytest.approx(expected_mean)
    assert est.sample_sd == pytest.approx(expected_sd)
    assert est.se == pytest.approx(expected_se)
    assert est.t_crit == pytest.approx(expected_t)
    assert est.ci_half_width == pytest.approx(expected_half)
    assert est.ci_low == pytest.approx(expected_mean - expected_half)
    assert est.ci_high == pytest.approx(expected_mean + expected_half)
    assert est.captures_true is True


def test_mean_caterpillar_coverage_and_reproducibility() -> None:
    cat1 = repeat_mean_experiments(mu_true=2.0, sigma=0.20, n=4, n_repeats=1000, conf_level=0.95, seed=42)
    cat2 = repeat_mean_experiments(mu_true=2.0, sigma=0.20, n=4, n_repeats=1000, conf_level=0.95, seed=42)

    assert cat1.n_captured + cat1.n_missed == 1000
    assert cat1.coverage_rate == pytest.approx(cat2.coverage_rate)
    # Exact Student-t 95% CI on Gaussian data must achieve ~95% empirical coverage
    assert 0.925 <= cat1.coverage_rate <= 0.975


def test_ols_exact_full_covariance_and_band_identity() -> None:
    fit = simulate_linear_fit(n=6, m_true=0.5, b_true=1.0, sigma=0.4, seed=99)

    # Compare against normal equations (X^T X)^{-1} s_e^2
    X = np.column_stack([fit.x, np.ones_like(fit.x)])
    beta = np.linalg.lstsq(X, fit.y, rcond=None)[0]
    rss = float(np.sum((fit.y - X @ beta) ** 2))
    s_e_sq = rss / (fit.n - 2)
    cov_expected = s_e_sq * np.linalg.inv(X.T @ X)

    assert fit.slope == pytest.approx(beta[0], rel=1e-12)
    assert fit.intercept == pytest.approx(beta[1], rel=1e-12)
    assert np.allclose(fit.cov, cov_expected, rtol=1e-12)
    # Off-diagonal covariance must be non-zero when x_mean != 0
    assert fit.cov[0, 1] != 0.0

    # Verify g^T Sigma g equals textbook s_e^2 * (1/N + (x - x_mean)^2 / S_xx)
    x_grid = np.linspace(-2.0, 15.0, 50)
    var_cov = fit.prediction_variance(x_grid)
    var_textbook = (fit.s_e ** 2) * (1.0 / fit.n + ((x_grid - fit.x_mean) ** 2) / fit.sxx)
    assert np.allclose(var_cov, var_textbook, rtol=1e-12)

    # Verify confidence band widens under extrapolation
    _, lo_mid, hi_mid = fit.confidence_band(np.array([fit.x_mean]))
    _, lo_edge, hi_edge = fit.confidence_band(np.array([10.0]))
    _, lo_ext, hi_ext = fit.confidence_band(np.array([15.0]))
    assert (hi_mid[0] - lo_mid[0]) < (hi_edge[0] - lo_edge[0]) < (hi_ext[0] - lo_ext[0])


def test_small_sample_student_t_multipliers() -> None:
    table = {row["N"]: row for row in student_t_reference_table()}
    assert table[3]["dof"] == 1
    assert table[3]["t_crit"] == pytest.approx(12.7062, rel=1e-4)
    assert table[4]["dof"] == 2
    assert table[4]["t_crit"] == pytest.approx(4.30265, rel=1e-4)
    assert table[30]["t_crit"] == pytest.approx(2.0484, rel=1e-4)


def test_curvature_inflates_residual_se_and_shifts_slope() -> None:
    rep_flat = simulate_repeated_line_fits(n=8, n_repeats=60, m_true=0.5, b_true=1.0, sigma=0.3, curvature=0.0, seed=7)
    rep_curv = simulate_repeated_line_fits(n=8, n_repeats=60, m_true=0.5, b_true=1.0, sigma=0.3, curvature=0.08, seed=7)

    assert rep_curv.mean_s_e > rep_flat.mean_s_e * 1.5
    assert float(np.mean(rep_curv.slopes)) > float(np.mean(rep_flat.slopes)) + 0.5


def test_foundations_plotting_and_export_smoke(tmp_path: Path) -> None:
    est = simulate_mean_experiment(seed=42)
    cat = repeat_mean_experiments(n_repeats=30, seed=42)
    fit4 = simulate_linear_fit(n=4, seed=42)
    rep4 = simulate_repeated_line_fits(n=4, n_repeats=20, seed=42)
    fit25 = simulate_linear_fit(n=25, seed=42)
    rep25 = simulate_repeated_line_fits(n=25, n_repeats=20, seed=42)
    fit_curv = simulate_linear_fit(n=8, curvature=0.06, seed=42)

    assert plot_mean_single_plotly(est) is not None
    assert plot_mean_caterpillar_plotly(cat) is not None
    assert plot_linear_fit_plotly(fit4, x_plot_max=14.0, repeated=rep4) is not None

    fig_cat = plot_mean_caterpillar_mpl(cat)
    saved = save_figure(fig_cat, tmp_path, "test_cat", formats=("png", "pdf"), dpi=120)
    plt.close(fig_cat)
    assert saved["png"].exists() and saved["pdf"].exists()

    fig_lin = plot_linear_fit_mpl(fit4, repeated=rep4)
    plt.close(fig_lin)

    fig_cmp = plot_sample_size_comparison_mpl(fit4, rep4, fit25, rep25)
    plt.close(fig_cmp)

    fig_ec = plot_extrapolation_curvature_mpl(fit4, fit_curv)
    plt.close(fig_ec)

    exp_lo = simulate_exponential_window_fit(fit_x_min=1.0, fit_x_max=6.0, seed=42)
    exp_hi = simulate_exponential_window_fit(fit_x_min=4.0, fit_x_max=9.0, seed=42)
    assert plot_exponential_curvature_plotly(exp_hi, show_residuals=True) is not None
    assert plot_exponential_curvature_plotly(exp_hi, show_residuals=False) is not None
    fig_exp = plot_exponential_curvature_mpl(exp_lo, exp_hi)
    plt.close(fig_exp)


def test_steep_exponential_curve_and_window_bias() -> None:
    y0 = true_exponential_curve(0.0, exp_amplitude=0.35)
    y5 = true_exponential_curve(5.0, exp_amplitude=0.35)
    y10 = true_exponential_curve(10.0, exp_amplitude=0.35)
    assert 0.85 < y0 < 1.05
    assert y5 == pytest.approx(0.9 + 0.4 + 0.35, rel=1e-9)
    assert y10 > 6.5  # Strongly J-bent LT2-like rise

    res_early = simulate_exponential_window_fit(
        n_total=11, exp_amplitude=0.45, sigma=0.10, fit_x_min=0.0, fit_x_max=5.0, seed=7
    )
    res_late = simulate_exponential_window_fit(
        n_total=11, exp_amplitude=0.45, sigma=0.10, fit_x_min=5.0, fit_x_max=10.0, seed=7
    )
    assert res_early.fit.n == 6
    assert res_late.fit.n == 6
    assert res_late.fit.slope > res_early.fit.slope * 3.0
    # Steep curvature creates large lack-of-fit inflating s_e well above true sigma
    assert res_late.fit.s_e > res_late.sigma_true * 2.0
