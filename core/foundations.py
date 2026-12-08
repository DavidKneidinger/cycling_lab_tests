"""Module 0: Statistical Foundations — Estimators, Linear Regression & Confidence Intervals.

Provides pure-Python simulation and exact small-sample Student-t inference for:
1. The sample mean as a noisy estimator and repeated-experiment 95% CI coverage
   (caterpillar plots), assuming independent Gaussian measurement noise.
2. Ordinary Least Squares (OLS) straight-line regression on N points with full
   2x2 covariance propagation, Student-t confidence bands, and repeated-fit fans.
3. Extrapolation variance flare and hidden quadratic curvature bias (bridging
   directly into step-test threshold estimation in Modules 1 and 2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


CONFIDENCE_LEVELS: dict[str, float] = {
    "68% (~1σ)": float(2.0 * stats.norm.cdf(1.0) - 1.0),
    "90%": 0.90,
    "95%": 0.95,
    "99%": 0.99,
}


@dataclass(frozen=True)
class MeanEstimate:
    """Single repeated-measurement experiment for estimating a true mean mu_true."""

    samples: np.ndarray
    mu_true: float
    sigma_true: float
    n: int
    sample_mean: float
    sample_sd: float
    se: float
    dof: int
    conf_level: float
    t_crit: float
    ci_half_width: float
    ci_low: float
    ci_high: float
    captures_true: bool
    seed: int | None = None


@dataclass(frozen=True)
class MeanCaterpillarResult:
    """Repeated independent mean-estimation experiments for visualising CI coverage."""

    mu_true: float
    sigma_true: float
    n: int
    conf_level: float
    n_repeats: int
    estimates: tuple[MeanEstimate, ...]
    n_captured: int
    n_missed: int
    coverage_rate: float
    mean_ci_width: float
    seed: int | None = None


@dataclass(frozen=True)
class LinearFitResult:
    """Exact OLS linear regression y = slope * x + intercept with full 2x2 covariance."""

    x: np.ndarray
    y: np.ndarray
    y_true_at_x: np.ndarray
    m_true: float
    b_true: float
    curvature: float
    sigma_true: float
    n: int
    dof: int
    conf_level: float
    t_crit: float
    slope: float
    intercept: float
    x_mean: float
    sxx: float
    rss: float
    s_e: float
    r_squared: float
    cov: np.ndarray  # 2x2 covariance matrix for [slope, intercept]
    se_slope: float
    se_intercept: float
    slope_ci: tuple[float, float]
    intercept_ci: tuple[float, float]
    seed: int | None = None

    def predict(self, x_grid: np.ndarray | float) -> np.ndarray | float:
        """Evaluate fitted mean line y_hat(x) = slope * x + intercept."""
        xg = np.asarray(x_grid, dtype=float)
        val = self.slope * xg + self.intercept
        if np.ndim(x_grid) == 0:
            return float(val)
        return val

    def prediction_variance(self, x_grid: np.ndarray | float) -> np.ndarray | float:
        """Exact Var(y_hat(x)) propagated from the full 2x2 covariance matrix."""
        xg = np.asarray(x_grid, dtype=float)
        # g(x) = [x, 1]^T -> g^T cov g = x^2 * cov[0,0] + 2*x*cov[0,1] + cov[1,1]
        var = (xg ** 2) * self.cov[0, 0] + 2.0 * xg * self.cov[0, 1] + self.cov[1, 1]
        var = np.maximum(0.0, var)
        if np.ndim(x_grid) == 0:
            return float(var)
        return var

    def confidence_band(
        self,
        x_grid: np.ndarray,
        conf_level: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (y_hat, lower, upper) Student-t confidence band for the mean line."""
        xg = np.asarray(x_grid, dtype=float)
        y_hat = np.asarray(self.predict(xg), dtype=float)
        se_line = np.sqrt(np.asarray(self.prediction_variance(xg), dtype=float))
        if conf_level is None:
            t_mult = self.t_crit
        else:
            alpha = 1.0 - _validate_conf_level(conf_level)
            t_mult = float(stats.t.ppf(1.0 - alpha / 2.0, df=self.dof))
        half = t_mult * se_line
        return y_hat, y_hat - half, y_hat + half


@dataclass(frozen=True)
class RepeatedLineFitsResult:
    """Collection of independent OLS fits drawn from the same underlying curve."""

    fits: tuple[LinearFitResult, ...]
    m_true: float
    b_true: float
    curvature: float
    sigma_true: float
    n: int
    x_min: float
    x_max: float
    conf_level: float
    n_repeats: int
    slopes: np.ndarray
    intercepts: np.ndarray
    slope_coverage: float
    intercept_coverage: float
    mean_s_e: float
    seed: int | None = None


def _validate_conf_level(conf_level: float) -> float:
    if not (0.0 < conf_level < 1.0):
        raise ValueError(f"conf_level must lie strictly in (0, 1); got {conf_level}.")
    return float(conf_level)


def true_polynomial_curve(
    x: np.ndarray | float,
    m_true: float = 0.5,
    b_true: float = 1.0,
    curvature: float = 0.0,
) -> np.ndarray | float:
    """Evaluate y_true(x) = b_true + m_true * x + curvature * x^2."""
    xv = np.asarray(x, dtype=float)
    val = b_true + m_true * xv + curvature * (xv ** 2)
    if np.ndim(x) == 0:
        return float(val)
    return val


def true_exponential_curve(
    x: np.ndarray | float,
    exp_amplitude: float = 0.35,
    base: float = 0.9,
    linear_slope: float = 0.08,
    exp_rate: float = 0.55,
    exp_center: float = 5.0,
) -> np.ndarray | float:
    """Evaluate strongly J-bent LT2-like curve: y(x) = 0.9 + 0.08*x + k*exp(0.55*(x - 5.0))."""
    xv = np.asarray(x, dtype=float)
    val = base + linear_slope * xv + exp_amplitude * np.exp(exp_rate * (xv - exp_center))
    if np.ndim(x) == 0:
        return float(val)
    return val


@dataclass(frozen=True)
class ExponentialWindowFitResult:
    """OLS straight-line fit restricted to a selectable window on a steep exponential curve."""

    x_all: np.ndarray
    y_all: np.ndarray
    y_true_all: np.ndarray
    included_mask: np.ndarray
    fit: LinearFitResult
    fit_x_min: float
    fit_x_max: float
    x_domain_min: float
    x_domain_max: float
    exp_amplitude: float
    base: float
    linear_slope: float
    exp_rate: float
    exp_center: float
    sigma_true: float
    residuals_included: np.ndarray
    lack_of_fit_included: np.ndarray
    seed: int | None = None

    def true_curve(self, x_grid: np.ndarray | float) -> np.ndarray | float:
        return true_exponential_curve(
            x_grid,
            exp_amplitude=self.exp_amplitude,
            base=self.base,
            linear_slope=self.linear_slope,
            exp_rate=self.exp_rate,
            exp_center=self.exp_center,
        )


def simulate_exponential_window_fit(
    n_total: int = 11,
    exp_amplitude: float = 0.35,
    sigma: float = 0.25,
    x_min: float = 0.0,
    x_max: float = 10.0,
    fit_x_min: float = 3.0,
    fit_x_max: float = 8.0,
    conf_level: float = 0.95,
    base: float = 0.9,
    linear_slope: float = 0.08,
    exp_rate: float = 0.55,
    exp_center: float = 5.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> ExponentialWindowFitResult:
    """Sample n_total points along the steep LT2-like exponential curve and fit OLS in [fit_x_min, fit_x_max]."""
    if n_total < 3:
        raise ValueError("n_total must be >= 3.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    if exp_amplitude < 0.0:
        raise ValueError("exp_amplitude must be non-negative.")
    if x_max <= x_min:
        raise ValueError("x_max must exceed x_min.")

    generator = rng if rng is not None else np.random.default_rng(seed)
    x_all = np.linspace(x_min, x_max, n_total, dtype=float)
    y_true_all = np.asarray(
        true_exponential_curve(
            x_all,
            exp_amplitude=exp_amplitude,
            base=base,
            linear_slope=linear_slope,
            exp_rate=exp_rate,
            exp_center=exp_center,
        ),
        dtype=float,
    )
    y_all = y_true_all + (generator.normal(0.0, sigma, size=n_total) if sigma > 0.0 else 0.0)

    included_mask = (x_all >= fit_x_min - 1e-9) & (x_all <= fit_x_max + 1e-9)
    if int(np.sum(included_mask)) < 3:
        raise ValueError(
            f"Fit window [{fit_x_min}, {fit_x_max}] contains fewer than 3 points ({int(np.sum(included_mask))})."
        )

    x_inc = x_all[included_mask]
    y_inc = y_all[included_mask]
    y_true_inc = y_true_all[included_mask]

    fit = fit_ols_line(
        x=x_inc,
        y=y_inc,
        conf_level=conf_level,
        m_true=linear_slope,
        b_true=base,
        curvature=0.0,
        sigma_true=sigma,
        seed=seed,
    )
    y_hat_inc = np.asarray(fit.predict(x_inc), dtype=float)
    residuals_inc = y_inc - y_hat_inc
    lack_of_fit_inc = y_hat_inc - y_true_inc

    return ExponentialWindowFitResult(
        x_all=x_all,
        y_all=y_all,
        y_true_all=y_true_all,
        included_mask=included_mask,
        fit=fit,
        fit_x_min=float(fit_x_min),
        fit_x_max=float(fit_x_max),
        x_domain_min=float(x_min),
        x_domain_max=float(x_max),
        exp_amplitude=float(exp_amplitude),
        base=float(base),
        linear_slope=float(linear_slope),
        exp_rate=float(exp_rate),
        exp_center=float(exp_center),
        sigma_true=float(sigma),
        residuals_included=residuals_inc,
        lack_of_fit_included=lack_of_fit_inc,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Tab 1: The Mean as an Estimator
# ---------------------------------------------------------------------------


def estimate_mean_ci(
    samples: np.ndarray,
    mu_true: float,
    sigma_true: float,
    conf_level: float = 0.95,
    seed: int | None = None,
) -> MeanEstimate:
    """Compute sample mean and exact Student-t confidence interval for a sample."""
    arr = np.asarray(samples, dtype=float)
    n = int(arr.size)
    if n < 2:
        raise ValueError("At least N=2 measurements are required for a Student-t CI.")
    cl = _validate_conf_level(conf_level)

    mean_val = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=1))
    se_val = sd_val / np.sqrt(n)
    dof = n - 1
    alpha = 1.0 - cl
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=dof))
    half = t_crit * se_val
    ci_low = mean_val - half
    ci_high = mean_val + half
    captures = bool(ci_low <= mu_true <= ci_high)

    return MeanEstimate(
        samples=arr.copy(),
        mu_true=float(mu_true),
        sigma_true=float(sigma_true),
        n=n,
        sample_mean=mean_val,
        sample_sd=sd_val,
        se=se_val,
        dof=dof,
        conf_level=cl,
        t_crit=t_crit,
        ci_half_width=half,
        ci_low=ci_low,
        ci_high=ci_high,
        captures_true=captures,
        seed=seed,
    )


def simulate_mean_experiment(
    mu_true: float = 2.0,
    sigma: float = 0.20,
    n: int = 4,
    conf_level: float = 0.95,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> MeanEstimate:
    """Draw N Gaussian observations N(mu_true, sigma^2) and compute Student-t CI."""
    if n < 2:
        raise ValueError("n must be >= 2.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    generator = rng if rng is not None else np.random.default_rng(seed)
    samples = generator.normal(loc=mu_true, scale=sigma, size=n)
    return estimate_mean_ci(samples, mu_true=mu_true, sigma_true=sigma, conf_level=conf_level, seed=seed)


def repeat_mean_experiments(
    mu_true: float = 2.0,
    sigma: float = 0.20,
    n: int = 4,
    n_repeats: int = 50,
    conf_level: float = 0.95,
    seed: int | None = None,
) -> MeanCaterpillarResult:
    """Repeat the N-point mean experiment n_repeats times to build a caterpillar plot."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1.")
    cl = _validate_conf_level(conf_level)
    rng = np.random.default_rng(seed)
    estimates = tuple(
        simulate_mean_experiment(
            mu_true=mu_true,
            sigma=sigma,
            n=n,
            conf_level=cl,
            seed=None,
            rng=rng,
        )
        for _ in range(n_repeats)
    )
    n_captured = sum(1 for est in estimates if est.captures_true)
    n_missed = n_repeats - n_captured
    coverage_rate = n_captured / n_repeats
    mean_ci_width = float(np.mean([2.0 * est.ci_half_width for est in estimates]))
    return MeanCaterpillarResult(
        mu_true=float(mu_true),
        sigma_true=float(sigma),
        n=int(n),
        conf_level=cl,
        n_repeats=int(n_repeats),
        estimates=estimates,
        n_captured=n_captured,
        n_missed=n_missed,
        coverage_rate=coverage_rate,
        mean_ci_width=mean_ci_width,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Tabs 2 & 3: Fitting a Straight Line to N Points + Extrapolation & Curvature
# ---------------------------------------------------------------------------


def fit_ols_line(
    x: np.ndarray,
    y: np.ndarray,
    conf_level: float = 0.95,
    m_true: float = 0.5,
    b_true: float = 1.0,
    curvature: float = 0.0,
    sigma_true: float = 0.5,
    seed: int | None = None,
) -> LinearFitResult:
    """Fit y = slope * x + intercept by exact OLS with full 2x2 covariance propagation.

    Computes OLS in centered coordinates u = x - x_mean for optimal numerical
    conditioning, then transforms parameters and the full 2x2 covariance matrix
    analytically back to (slope, intercept).
    """
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    if xv.shape != yv.shape or xv.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of identical length.")
    n = int(xv.size)
    if n < 3:
        raise ValueError("At least N=3 points are required for OLS inference (dof = N - 2 >= 1).")
    cl = _validate_conf_level(conf_level)

    x_mean = float(np.mean(xv))
    y_mean = float(np.mean(yv))
    u = xv - x_mean
    sxx = float(np.dot(u, u))
    if sxx <= 0.0:
        raise ValueError("x values must have positive variance.")

    slope = float(np.dot(u, yv - y_mean) / sxx)
    intercept_centered = y_mean
    intercept = float(intercept_centered - slope * x_mean)

    y_hat = slope * xv + intercept
    residuals = yv - y_hat
    rss = float(np.dot(residuals, residuals))
    dof = n - 2
    s_e_sq = rss / dof
    s_e = float(np.sqrt(s_e_sq))

    sst = float(np.dot(yv - y_mean, yv - y_mean))
    r_squared = float(1.0 - rss / sst) if sst > 0.0 else 1.0

    # Centered covariance for [slope, intercept_centered] is diagonal:
    #   Var(slope) = s_e^2 / sxx
    #   Var(intercept_centered) = s_e^2 / n
    #   Cov(slope, intercept_centered) = 0
    # Transform J = [[1, 0], [-x_mean, 1]] gives exact covariance for [slope, intercept]:
    #   Var(intercept) = s_e^2 * (1/n + x_mean^2 / sxx)
    #   Cov(slope, intercept) = -x_mean * s_e^2 / sxx
    var_slope = s_e_sq / sxx
    var_intercept = s_e_sq * (1.0 / n + (x_mean ** 2) / sxx)
    cov_slope_intercept = -x_mean * s_e_sq / sxx
    cov = np.array(
        [
            [var_slope, cov_slope_intercept],
            [cov_slope_intercept, var_intercept],
        ],
        dtype=float,
    )

    se_slope = float(np.sqrt(var_slope))
    se_intercept = float(np.sqrt(var_intercept))

    alpha = 1.0 - cl
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=dof))
    slope_ci = (slope - t_crit * se_slope, slope + t_crit * se_slope)
    intercept_ci = (intercept - t_crit * se_intercept, intercept + t_crit * se_intercept)

    y_true_at_x = np.asarray(true_polynomial_curve(xv, m_true=m_true, b_true=b_true, curvature=curvature), dtype=float)

    return LinearFitResult(
        x=xv.copy(),
        y=yv.copy(),
        y_true_at_x=y_true_at_x,
        m_true=float(m_true),
        b_true=float(b_true),
        curvature=float(curvature),
        sigma_true=float(sigma_true),
        n=n,
        dof=dof,
        conf_level=cl,
        t_crit=t_crit,
        slope=slope,
        intercept=intercept,
        x_mean=x_mean,
        sxx=sxx,
        rss=rss,
        s_e=s_e,
        r_squared=r_squared,
        cov=cov,
        se_slope=se_slope,
        se_intercept=se_intercept,
        slope_ci=slope_ci,
        intercept_ci=intercept_ci,
        seed=seed,
    )


def simulate_linear_fit(
    n: int = 4,
    m_true: float = 0.5,
    b_true: float = 1.0,
    sigma: float = 0.5,
    x_min: float = 0.0,
    x_max: float = 10.0,
    curvature: float = 0.0,
    conf_level: float = 0.95,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> LinearFitResult:
    """Sample N equally-spaced points on [x_min, x_max] with Gaussian noise and fit OLS."""
    if n < 3:
        raise ValueError("n must be >= 3.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    if x_max <= x_min:
        raise ValueError("x_max must exceed x_min.")

    generator = rng if rng is not None else np.random.default_rng(seed)
    x = np.linspace(x_min, x_max, n, dtype=float)
    y_true = np.asarray(true_polynomial_curve(x, m_true=m_true, b_true=b_true, curvature=curvature), dtype=float)
    y_obs = y_true + (generator.normal(0.0, sigma, size=n) if sigma > 0.0 else 0.0)
    return fit_ols_line(
        x=x,
        y=y_obs,
        conf_level=conf_level,
        m_true=m_true,
        b_true=b_true,
        curvature=curvature,
        sigma_true=sigma,
        seed=seed,
    )


def simulate_repeated_line_fits(
    n: int = 4,
    n_repeats: int = 40,
    m_true: float = 0.5,
    b_true: float = 1.0,
    sigma: float = 0.5,
    x_min: float = 0.0,
    x_max: float = 10.0,
    curvature: float = 0.0,
    conf_level: float = 0.95,
    seed: int | None = None,
) -> RepeatedLineFitsResult:
    """Run n_repeats independent noisy OLS fits from the exact same underlying curve."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1.")
    cl = _validate_conf_level(conf_level)
    rng = np.random.default_rng(seed)
    fits = tuple(
        simulate_linear_fit(
            n=n,
            m_true=m_true,
            b_true=b_true,
            sigma=sigma,
            x_min=x_min,
            x_max=x_max,
            curvature=curvature,
            conf_level=cl,
            seed=None,
            rng=rng,
        )
        for _ in range(n_repeats)
    )
    slopes = np.array([f.slope for f in fits], dtype=float)
    intercepts = np.array([f.intercept for f in fits], dtype=float)
    slope_cov = float(np.mean([f.slope_ci[0] <= m_true <= f.slope_ci[1] for f in fits]))
    intercept_cov = float(np.mean([f.intercept_ci[0] <= b_true <= f.intercept_ci[1] for f in fits]))
    mean_s_e = float(np.mean([f.s_e for f in fits]))

    return RepeatedLineFitsResult(
        fits=fits,
        m_true=float(m_true),
        b_true=float(b_true),
        curvature=float(curvature),
        sigma_true=float(sigma),
        n=int(n),
        x_min=float(x_min),
        x_max=float(x_max),
        conf_level=cl,
        n_repeats=int(n_repeats),
        slopes=slopes,
        intercepts=intercepts,
        slope_coverage=slope_cov,
        intercept_coverage=intercept_cov,
        mean_s_e=mean_s_e,
        seed=seed,
    )


def student_t_reference_table(
    n_values: tuple[int, ...] = (3, 4, 5, 10, 25, 30),
    conf_level: float = 0.95,
) -> list[dict[str, float | int]]:
    """Return Student-t critical values for linear regression (dof = N - 2)."""
    cl = _validate_conf_level(conf_level)
    alpha = 1.0 - cl
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    rows: list[dict[str, float | int]] = []
    for n in n_values:
        dof = n - 2
        t_val = float(stats.t.ppf(1.0 - alpha / 2.0, df=dof))
        rows.append(
            {
                "N": n,
                "dof": dof,
                "t_crit": t_val,
                "ratio_vs_normal": t_val / z_crit,
            }
        )
    return rows
