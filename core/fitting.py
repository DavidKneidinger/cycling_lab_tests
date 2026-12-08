"""Piecewise linear ODR/WLS fitting, full covariance propagation, auto-cut, and LT2 Monte Carlo.

Statistical & Numerical Invariants enforced:
1. Full 2x2 parameter covariance propagation for both single-line confidence bands
   and two-line intersection uncertainty (never ignoring slope-intercept covariance).
2. Shared x-axis conditioning: both lines are fitted in centered coordinates
   u = x - x0 where x0 = mean(x_all), then the intersection is shifted back
   x* = x0 + u*.
3. Explicit covariance scaling modes:
   - "lack_of_fit" (default): Sigma_k = cov_beta_k * max(1.0, res_var_k)
   - "measurement":           Sigma_k = cov_beta_k
4. Honest small-sample confidence intervals:
   - "1sigma": +/- 1 * SE
   - "95ci":   Student-t with dof = n_k - 2 (single lines) and Welch-Satterthwaite
               effective dof (LT2 intersection).
5. Explicit detection and counting of degenerate Monte Carlo draws (m1 >= m2,
   intersection outside test power range, or numerical fit failure).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*scipy\\.odr.*")
    from scipy import odr

from core.generator import AthleteProfile, NoiseModel, StepProtocol, simulate_step_test

FitMethod = Literal["odr", "wls"]
CovMode = Literal["lack_of_fit", "measurement"]
IntervalMode = Literal["95ci", "1sigma"]
SplitMode = Literal["fixed", "auto"]
FitStatus = Literal["valid", "degenerate_slope", "degenerate_out_of_range", "degenerate_fit_error"]


def _linear_model(beta: np.ndarray, u: np.ndarray) -> np.ndarray:
    return beta[0] * u + beta[1]


def _linear_fjacb(beta: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.vstack([u, np.ones_like(u)])


def _linear_fjacd(beta: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.full_like(u, beta[0], dtype=float)


def line_prediction_variance(u: float | np.ndarray, cov: np.ndarray) -> float | np.ndarray:
    """Compute exact full-covariance prediction variance g(u)^T Sigma g(u).

    For y_hat(u) = m * u + b with g(u) = [u, 1]^T:
        Var(y_hat(u)) = u^2 * Sigma_00 + 2 * u * Sigma_01 + Sigma_11
    """
    cov_arr = np.asarray(cov, dtype=float)
    if cov_arr.shape != (2, 2):
        raise ValueError(f"Expected 2x2 covariance matrix, got shape {cov_arr.shape}.")
    u_arr = np.asarray(u, dtype=float)
    var = (u_arr ** 2) * cov_arr[0, 0] + 2.0 * u_arr * cov_arr[0, 1] + cov_arr[1, 1]
    var = np.maximum(0.0, var)
    if np.ndim(u) == 0:
        return float(var)
    return var


def welch_satterthwaite_dof(v1: float, dof1: float, v2: float, dof2: float) -> float:
    """Welch-Satterthwaite effective degrees of freedom for sum of two variances V1 + V2."""
    if v1 < 0.0 or v2 < 0.0:
        raise ValueError("Variance components v1 and v2 must be non-negative.")
    if dof1 <= 0.0 or dof2 <= 0.0:
        return float("nan")
    total_v = v1 + v2
    if total_v <= 0.0:
        return float("nan")
    denom = (v1 ** 2) / dof1 + (v2 ** 2) / dof2
    if denom <= 0.0:
        return float("nan")
    return float((total_v ** 2) / denom)


def _critical_multiplier(interval_mode: IntervalMode, dof: float) -> float:
    """Return 1.0 for 1sigma or two-sided 95% Student-t quantile for 95ci."""
    if interval_mode == "1sigma":
        return 1.0
    if interval_mode == "95ci":
        if not np.isfinite(dof) or dof <= 0.0:
            return float("nan")
        return float(stats.t.ppf(0.975, df=dof))
    raise ValueError(f"Unknown interval_mode: {interval_mode!r}")


@dataclass(frozen=True)
class LineFitResult:
    """Fitted straight-line segment y = m * (x - x0) + b with full 2x2 covariance."""

    method: FitMethod
    cov_mode: CovMode
    interval_mode: IntervalMode
    x0: float
    slope: float
    intercept_shifted: float
    intercept_unshifted: float
    cov_raw: np.ndarray
    cov_scaled: np.ndarray
    cov_scale_factor: float
    res_var: float
    sum_square: float
    n_points: int
    dof: int
    t_crit: float
    sd_beta_odr: np.ndarray | None = None

    def predict(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate fitted line at power x."""
        u = np.asarray(x, dtype=float) - self.x0
        y_hat = self.slope * u + self.intercept_shifted
        if np.ndim(x) == 0:
            return float(y_hat)
        return y_hat

    def predict_band(
        self,
        x: np.ndarray,
        interval_mode: IntervalMode | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (y_hat, se, y_low, y_high) across grid `x` using full covariance."""
        mode = self.interval_mode if interval_mode is None else interval_mode
        u = np.asarray(x, dtype=float) - self.x0
        y_hat = self.slope * u + self.intercept_shifted
        var = np.asarray(line_prediction_variance(u, self.cov_scaled), dtype=float)
        se = np.sqrt(var)
        mult = _critical_multiplier(mode, float(self.dof))
        half = mult * se
        return y_hat, se, y_hat - half, y_hat + half


@dataclass(frozen=True)
class PiecewiseFitResult:
    """Two-segment piecewise linear fit and covariance-propagated LT2 intersection."""

    split_idx: int
    start_idx: int
    x0: float
    line1: LineFitResult
    line2: LineFitResult
    total_sum_square: float
    valid: bool
    status: FitStatus
    x_star: float
    u_star: float
    y_star: float
    v1: float
    v2: float
    se_x_star: float
    se_y_star: float
    dof_eff: float
    t_crit: float
    ci_half_width: float
    ci_low: float
    ci_high: float
    ci_width: float
    method: FitMethod
    cov_mode: CovMode
    interval_mode: IntervalMode
    line1_end_idx: int | None = None
    line2_start_idx: int | None = None
    line2_end_idx: int | None = None

    @property
    def seg1_slice(self) -> slice:
        end = self.line1_end_idx if self.line1_end_idx is not None else self.split_idx
        return slice(self.start_idx, end)

    @property
    def seg2_slice(self) -> slice:
        start = self.line2_start_idx if self.line2_start_idx is not None else self.split_idx
        return slice(start, self.line2_end_idx)


@dataclass(frozen=True)
class LT2MonteCarloResult:
    """Monte Carlo uncertainty analysis for piecewise linear LT2 estimation."""

    lt2_powers: np.ndarray
    lt2_lactates: np.ndarray
    analytical_ses: np.ndarray
    analytical_ci_lows: np.ndarray
    analytical_ci_highs: np.ndarray
    chosen_splits: np.ndarray
    n_total: int
    n_valid: int
    n_degenerate_slope: int
    n_degenerate_out_of_range: int
    n_degenerate_fit_error: int
    n_degenerate_total: int
    split_mode: SplitMode
    method: FitMethod
    cov_mode: CovMode
    interval_mode: IntervalMode
    seed: int | None
    mean: float
    median: float
    sd: float
    ci_95_low: float
    ci_95_high: float
    width_95: float
    iqr: float
    median_analytical_ci_width: float
    split_counts: dict[int, int]
    sample_fits: tuple[PiecewiseFitResult, ...] = ()


def _wls_initial_guess(u: np.ndarray, y: np.ndarray, sy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Exact closed-form Weighted Least Squares (y-error only) in shifted coord u."""
    w = 1.0 / np.maximum(sy, 1e-12) ** 2
    X = np.column_stack([u, np.ones_like(u)])
    XtW = X.T * w
    XtWX = XtW @ X
    XtWy = XtW @ y
    cov_raw = np.linalg.inv(XtWX)
    beta = cov_raw @ XtWy
    resid = y - X @ beta
    sum_square = float(np.sum(w * (resid ** 2)))
    dof = len(u) - 2
    res_var = sum_square / dof if dof > 0 else float("nan")
    return beta, cov_raw, sum_square, res_var


def fit_single_line(
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    x0: float,
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
) -> LineFitResult:
    """Fit a single linear segment y = m * (x - x0) + b via ODR or WLS.

    Parameters
    ----------
    x, y : np.ndarray
        Stage power and lactate observations for this segment.
    sx, sy : np.ndarray
        Standard deviations for x (power) and y (lactate).
    x0 : float
        Shared x-axis shift (typically mean(x_all)) for numerical conditioning.
    method : {"odr", "wls"}
        "odr" uses scipy.odr (errors in both x and y); "wls" uses weighted least
        squares on y only.
    cov_mode : {"lack_of_fit", "measurement"}
        "lack_of_fit": Sigma = cov_beta * max(1.0, res_var) (default).
        "measurement": Sigma = cov_beta.
    interval_mode : {"95ci", "1sigma"}
        Confidence interval multiplier mode.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    sx_arr = np.asarray(sx, dtype=float)
    sy_arr = np.asarray(sy, dtype=float)

    n = len(x_arr)
    if n < 3:
        raise ValueError(f"At least 3 points are required for honest inference (dof = n - 2 >= 1); got {n}.")
    if not (len(y_arr) == len(sx_arr) == len(sy_arr) == n):
        raise ValueError("x, y, sx, sy must have identical length.")

    u = x_arr - float(x0)
    dof = n - 2

    # Compute WLS solution (exact for method="wls" and ideal starting guess for ODR)
    beta_wls, cov_wls, ss_wls, rv_wls = _wls_initial_guess(u, y_arr, sy_arr)

    sd_beta_odr: np.ndarray | None = None
    if method == "wls":
        beta = beta_wls
        cov_raw = cov_wls
        sum_square = ss_wls
        res_var = rv_wls
    elif method == "odr":
        # Guard strictly positive sx, sy for scipy.odr.RealData
        sx_safe = np.maximum(sx_arr, 1e-12)
        sy_safe = np.maximum(sy_arr, 1e-12)
        data = odr.RealData(u, y_arr, sx=sx_safe, sy=sy_safe)
        model = odr.Model(_linear_model, fjacb=_linear_fjacb, fjacd=_linear_fjacd)
        runner = odr.ODR(data, model, beta0=beta_wls, maxit=200, sstol=1e-13, partol=1e-13)
        runner.set_job(deriv=2)
        out = runner.run()
        beta = np.asarray(out.beta, dtype=float)
        # In scipy.odr, out.cov_beta is the unscaled covariance matrix (pure measurement
        # covariance), whereas out.sd_beta = sqrt(diag(out.cov_beta * out.res_var)).
        cov_raw = np.asarray(out.cov_beta, dtype=float)
        res_var = float(out.res_var)
        sum_square = float(out.sum_square)
        sd_beta_odr = np.asarray(out.sd_beta, dtype=float)
    else:
        raise ValueError(f"Unknown fitting method: {method!r}. Expected 'odr' or 'wls'.")

    # Symmetrize tiny floating-point asymmetry in covariance
    cov_raw = 0.5 * (cov_raw + cov_raw.T)

    if cov_mode == "lack_of_fit":
        scale_factor = float(max(1.0, res_var))
    elif cov_mode == "measurement":
        scale_factor = 1.0
    else:
        raise ValueError(f"Unknown cov_mode: {cov_mode!r}. Expected 'lack_of_fit' or 'measurement'.")

    cov_scaled = cov_raw * scale_factor
    slope = float(beta[0])
    intercept_shifted = float(beta[1])
    intercept_unshifted = float(intercept_shifted - slope * x0)
    t_crit = _critical_multiplier(interval_mode, float(dof))

    return LineFitResult(
        method=method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
        x0=float(x0),
        slope=slope,
        intercept_shifted=intercept_shifted,
        intercept_unshifted=intercept_unshifted,
        cov_raw=cov_raw,
        cov_scaled=cov_scaled,
        cov_scale_factor=scale_factor,
        res_var=res_var,
        sum_square=sum_square,
        n_points=n,
        dof=dof,
        t_crit=t_crit,
        sd_beta_odr=sd_beta_odr,
    )


def fit_piecewise_ranges(
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    line1_range: tuple[int, int],
    line2_range: tuple[int, int],
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
    min_points: int = 3,
) -> PiecewiseFitResult:
    """Fit two arbitrary index windows [l1_start:l1_end] and [l2_start:l2_end] with full covariance propagation.

    Both ranges are Python half-open index intervals `[start, end)` (so `end - start` points).
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    sx_arr = np.asarray(sx, dtype=float)
    sy_arr = np.asarray(sy, dtype=float)
    n = len(x_arr)

    l1_start, l1_end = int(line1_range[0]), int(line1_range[1])
    l2_start, l2_end = int(line2_range[0]), int(line2_range[1])

    if l1_start < 0 or l1_end > n or (l1_end - l1_start) < min_points:
        raise ValueError(f"Invalid line1_range={line1_range} for n={n}, min_points={min_points}.")
    if l2_start < 0 or l2_end > n or (l2_end - l2_start) < min_points:
        raise ValueError(f"Invalid line2_range={line2_range} for n={n}, min_points={min_points}.")

    used_idx = np.unique(np.concatenate([np.arange(l1_start, l1_end), np.arange(l2_start, l2_end)]))
    x0 = float(np.mean(x_arr[used_idx]))
    x_min = float(np.min(x_arr))
    x_max = float(np.max(x_arr))

    line1 = fit_single_line(
        x_arr[l1_start:l1_end],
        y_arr[l1_start:l1_end],
        sx_arr[l1_start:l1_end],
        sy_arr[l1_start:l1_end],
        x0=x0,
        method=method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
    )
    line2 = fit_single_line(
        x_arr[l2_start:l2_end],
        y_arr[l2_start:l2_end],
        sx_arr[l2_start:l2_end],
        sy_arr[l2_start:l2_end],
        x0=x0,
        method=method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
    )

    total_ss = float(line1.sum_square + line2.sum_square)
    dm = line2.slope - line1.slope

    if not np.isfinite(dm) or dm <= 1e-12:
        return PiecewiseFitResult(
            split_idx=l2_start,
            start_idx=l1_start,
            x0=x0,
            line1=line1,
            line2=line2,
            total_sum_square=total_ss,
            valid=False,
            status="degenerate_slope",
            x_star=float("nan"),
            u_star=float("nan"),
            y_star=float("nan"),
            v1=float("nan"),
            v2=float("nan"),
            se_x_star=float("nan"),
            se_y_star=float("nan"),
            dof_eff=float("nan"),
            t_crit=float("nan"),
            ci_half_width=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            ci_width=float("nan"),
            method=method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
            line1_end_idx=l1_end,
            line2_start_idx=l2_start,
            line2_end_idx=l2_end,
        )

    u_star = float((line1.intercept_shifted - line2.intercept_shifted) / dm)
    x_star = float(x0 + u_star)
    y_star = float(line1.slope * u_star + line1.intercept_shifted)

    var_y1_at_u = float(line_prediction_variance(u_star, line1.cov_scaled))
    var_y2_at_u = float(line_prediction_variance(u_star, line2.cov_scaled))
    v1 = var_y1_at_u / (dm ** 2)
    v2 = var_y2_at_u / (dm ** 2)
    se_x_star = float(np.sqrt(max(0.0, v1 + v2)))

    vy1 = ((line2.slope / dm) ** 2) * var_y1_at_u
    vy2 = ((line1.slope / dm) ** 2) * var_y2_at_u
    se_y_star = float(np.sqrt(max(0.0, vy1 + vy2)))

    dof_eff = welch_satterthwaite_dof(v1, float(line1.dof), v2, float(line2.dof))
    t_crit = _critical_multiplier(interval_mode, dof_eff)
    ci_half_width = float(t_crit * se_x_star)
    ci_low = float(x_star - ci_half_width)
    ci_high = float(x_star + ci_half_width)
    ci_width = float(2.0 * ci_half_width)

    if not np.isfinite(x_star) or x_star < x_min or x_star > x_max:
        status: FitStatus = "degenerate_out_of_range"
        valid = False
    else:
        status = "valid"
        valid = True

    return PiecewiseFitResult(
        split_idx=l2_start,
        start_idx=l1_start,
        x0=x0,
        line1=line1,
        line2=line2,
        total_sum_square=total_ss,
        valid=valid,
        status=status,
        x_star=x_star,
        u_star=u_star,
        y_star=y_star,
        v1=v1,
        v2=v2,
        se_x_star=se_x_star,
        se_y_star=se_y_star,
        dof_eff=dof_eff,
        t_crit=t_crit,
        ci_half_width=ci_half_width,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_width=ci_width,
        method=method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
        line1_end_idx=l1_end,
        line2_start_idx=l2_start,
        line2_end_idx=l2_end,
    )


def fit_piecewise_linear(
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    split_idx: int,
    start_idx: int = 0,
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
    min_points: int = 3,
) -> PiecewiseFitResult:
    """Fit two disjoint linear segments and propagate full covariance to LT2 intersection.

    Line 1 uses indices [start_idx : split_idx].
    Line 2 uses indices [split_idx : n].
    Both lines share x0 = mean(x[start_idx:]).
    """
    n = len(np.asarray(x))
    if start_idx < 0 or split_idx - start_idx < min_points or n - split_idx < min_points:
        raise ValueError(
            f"Invalid split_idx={split_idx} with start_idx={start_idx}, n={n}, min_points={min_points}."
        )
    return fit_piecewise_ranges(
        x=x,
        y=y,
        sx=sx,
        sy=sy,
        line1_range=(start_idx, split_idx),
        line2_range=(split_idx, n),
        method=method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
        min_points=min_points,
    )


def valid_split_indices(n_points: int, start_idx: int = 0, min_points: int = 3) -> list[int]:
    """Return all valid split indices k where Line 1 has >= min_points and Line 2 has >= min_points."""
    low = start_idx + min_points
    high = n_points - min_points
    if low > high:
        return []
    return list(range(low, high + 1))


def sweep_all_splits(
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    start_idx: int = 0,
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
    min_points: int = 3,
) -> list[PiecewiseFitResult]:
    """Fit every valid split index k to expose cut-point sensitivity."""
    splits = valid_split_indices(len(x), start_idx=start_idx, min_points=min_points)
    if not splits:
        raise ValueError(
            f"Not enough points (n={len(x)}, start_idx={start_idx}) for min_points={min_points} per segment."
        )
    return [
        fit_piecewise_linear(
            x=x,
            y=y,
            sx=sx,
            sy=sy,
            split_idx=k,
            start_idx=start_idx,
            method=method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
            min_points=min_points,
        )
        for k in splits
    ]


def find_best_split(
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    start_idx: int = 0,
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
    min_points: int = 3,
) -> PiecewiseFitResult:
    """Auto-cut: select the valid split minimizing total weighted residual sum of squares."""
    candidates = sweep_all_splits(
        x=x,
        y=y,
        sx=sx,
        sy=sy,
        start_idx=start_idx,
        method=method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
        min_points=min_points,
    )
    valid_candidates = [c for c in candidates if c.valid]
    if valid_candidates:
        return min(valid_candidates, key=lambda c: c.total_sum_square)
    # No valid split exists: return the lowest-residual candidate with its degenerate status preserved
    return min(candidates, key=lambda c: c.total_sum_square)


def run_lt2_monte_carlo(
    athlete: AthleteProfile,
    protocol: StepProtocol,
    noise: NoiseModel,
    n_sim: int = 500,
    seed: int | None = 42,
    split_mode: SplitMode = "fixed",
    split_idx: int | None = None,
    start_idx: int = 0,
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
    min_points: int = 3,
    oracle_sd: bool = False,
    line1_range: tuple[int, int] | None = None,
    line2_range: tuple[int, int] | None = None,
    max_stored_fits: int = 40,
) -> LT2MonteCarloResult:
    """Run Monte Carlo simulation for piecewise linear LT2 uncertainty.

    Explicitly detects and counts all degenerate draws (m1 >= m2, intersection
    outside the test power range, or fit error) without crashing or silently
    dropping them.
    """
    if n_sim < 1:
        raise ValueError("n_sim must be >= 1.")

    # If fixed split_idx is not supplied and custom ranges are not supplied, pick noiseless auto-cut split
    if split_mode == "fixed" and split_idx is None and (line1_range is None or line2_range is None):
        p_true = protocol.powers
        l_true = np.asarray(athlete.true_lactate(p_true), dtype=float)
        sx_true = np.asarray(noise.power_sd(p_true), dtype=float)
        sy_true = np.asarray(noise.lactate_sd(l_true), dtype=float)
        best_noiseless = find_best_split(
            p_true,
            l_true,
            sx_true,
            sy_true,
            start_idx=start_idx,
            method=method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
            min_points=min_points,
        )
        split_idx = best_noiseless.split_idx

    rng = np.random.default_rng(seed)

    lt2_powers: list[float] = []
    lt2_lactates: list[float] = []
    analytical_ses: list[float] = []
    analytical_ci_lows: list[float] = []
    analytical_ci_highs: list[float] = []
    chosen_splits: list[int] = []
    sample_fits: list[PiecewiseFitResult] = []

    n_deg_slope = 0
    n_deg_range = 0
    n_deg_err = 0

    for _ in range(n_sim):
        sim = simulate_step_test(athlete, protocol, noise, oracle_sd=oracle_sd, rng=rng)
        try:
            if split_mode == "fixed":
                if line1_range is not None and line2_range is not None:
                    res = fit_piecewise_ranges(
                        sim.power_obs,
                        sim.lac_obs,
                        sim.power_sd,
                        sim.lac_sd,
                        line1_range=line1_range,
                        line2_range=line2_range,
                        method=method,
                        cov_mode=cov_mode,
                        interval_mode=interval_mode,
                        min_points=min_points,
                    )
                else:
                    assert split_idx is not None
                    res = fit_piecewise_linear(
                        sim.power_obs,
                        sim.lac_obs,
                        sim.power_sd,
                        sim.lac_sd,
                        split_idx=split_idx,
                        start_idx=start_idx,
                        method=method,
                        cov_mode=cov_mode,
                        interval_mode=interval_mode,
                        min_points=min_points,
                    )
            elif split_mode == "auto":
                res = find_best_split(
                    sim.power_obs,
                    sim.lac_obs,
                    sim.power_sd,
                    sim.lac_sd,
                    start_idx=start_idx,
                    method=method,
                    cov_mode=cov_mode,
                    interval_mode=interval_mode,
                    min_points=min_points,
                )
            else:
                raise ValueError(f"Unknown split_mode: {split_mode!r}")
        except Exception:
            n_deg_err += 1
            continue

        if res.valid and np.isfinite(res.x_star) and np.isfinite(res.se_x_star):
            lt2_powers.append(res.x_star)
            lt2_lactates.append(res.y_star)
            analytical_ses.append(res.se_x_star)
            analytical_ci_lows.append(res.ci_low)
            analytical_ci_highs.append(res.ci_high)
            chosen_splits.append(res.split_idx)
            if len(sample_fits) < max_stored_fits:
                sample_fits.append(res)
        elif res.status == "degenerate_slope":
            n_deg_slope += 1
        elif res.status == "degenerate_out_of_range":
            n_deg_range += 1
        else:
            n_deg_err += 1

    powers_arr = np.asarray(lt2_powers, dtype=float)
    lacs_arr = np.asarray(lt2_lactates, dtype=float)
    ses_arr = np.asarray(analytical_ses, dtype=float)
    lows_arr = np.asarray(analytical_ci_lows, dtype=float)
    highs_arr = np.asarray(analytical_ci_highs, dtype=float)
    splits_arr = np.asarray(chosen_splits, dtype=int)

    n_valid = int(len(powers_arr))
    n_deg_total = n_deg_slope + n_deg_range + n_deg_err

    if n_valid > 0:
        mean = float(np.mean(powers_arr))
        median = float(np.median(powers_arr))
        sd = float(np.std(powers_arr, ddof=1)) if n_valid > 1 else 0.0
        ci_low, ci_high = (float(v) for v in np.percentile(powers_arr, [2.5, 97.5]))
        q25, q75 = (float(v) for v in np.percentile(powers_arr, [25.0, 75.0]))
        width_95 = ci_high - ci_low
        iqr = q75 - q25
        median_analytical_ci_width = float(np.median(highs_arr - lows_arr))
        unique, counts = np.unique(splits_arr, return_counts=True)
        split_counts = {int(k): int(c) for k, c in zip(unique, counts)}
    else:
        mean = median = sd = ci_low = ci_high = width_95 = iqr = median_analytical_ci_width = float("nan")
        split_counts = {}

    return LT2MonteCarloResult(
        lt2_powers=powers_arr,
        lt2_lactates=lacs_arr,
        analytical_ses=ses_arr,
        analytical_ci_lows=lows_arr,
        analytical_ci_highs=highs_arr,
        chosen_splits=splits_arr,
        n_total=n_sim,
        n_valid=n_valid,
        n_degenerate_slope=n_deg_slope,
        n_degenerate_out_of_range=n_deg_range,
        n_degenerate_fit_error=n_deg_err,
        n_degenerate_total=n_deg_total,
        split_mode=split_mode,
        method=method,
        cov_mode=cov_mode,
        interval_mode=interval_mode,
        seed=seed,
        mean=mean,
        median=median,
        sd=sd,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        width_95=width_95,
        iqr=iqr,
        median_analytical_ci_width=median_analytical_ci_width,
        split_counts=split_counts,
        sample_fits=tuple(sample_fits),
    )
