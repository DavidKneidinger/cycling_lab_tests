"""Module 2: Spiroergometry Threshold Detection (VT1, VT2), Fit Windows, Full-Covariance CIs & FATmax.

Implements:
    - Stoichiometric Fat & CHO oxidation (Jeukendrup & Wallis, 2005)
    - VT1 detection via piecewise 2-line V-Slope regression (VCO2 vs. VO2) with
      user-selectable fit window (grey excluded vs. active Segment 1 / Segment 2 points)
    - VT2 detection via piecewise 2-line VE vs. VCO2 regression with user-selectable fit window
    - Full 2x2 parameter covariance propagation (centered coordinates u = x - x0) with
      Welch-Satterthwaite Student-t 95% CIs, comparing:
        * Naive 95% CI: treating all N smoothed points as independent
        * Autocorrelation-adjusted 95% CI: inflating covariance and reducing dof using N_eff
    - FATmax curve-method comparison (Smoothed Peak, Step-End Average, Poly Fit, >=90% Zone)
    - Monte Carlo repeatability engine (`monte_carlo_spiro`) with explicit RNG seed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

from core.fitting import line_prediction_variance, welch_satterthwaite_dof
from core.spiro_generator import (
    SpiroAthleteProfile,
    SpiroNoiseModel,
    SpiroStepProtocol,
    SpiroTestData,
    simulate_spiro_test,
)
from core.spiro_smoothing import (
    SmoothedSpiroData,
    SmoothingMethod,
    apply_spiro_smoothing,
    compute_autocorrelation_metrics,
)

FatmaxMethod = Literal["smoothed_peak", "step_end_avg", "poly_fit"]

FATMAX_METHOD_LABELS: dict[FatmaxMethod, str] = {
    "smoothed_peak": "Smoothed Curve Peak",
    "step_end_avg": "Step-End Average Peak",
    "poly_fit": "Polynomial Curve Fit",
}


def compute_fat_cho(
    vo2: np.ndarray | float,
    vco2: np.ndarray | float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Jeukendrup & Wallis (2005) stoichiometry in g/h."""
    v_o2 = np.asarray(vo2, dtype=float)
    v_co2 = np.asarray(vco2, dtype=float)
    fat = 60.0 * np.maximum(0.0, 1.695 * v_o2 - 1.701 * v_co2)
    cho = 60.0 * np.maximum(0.0, 4.210 * v_co2 - 2.962 * v_o2)
    if np.ndim(vo2) == 0 and np.ndim(vco2) == 0:
        return float(fat), float(cho)
    return fat, cho


@dataclass(frozen=True)
class PiecewiseThresholdResult:
    """Result of a 2-segment piecewise linear regression threshold detector (VT1 or VT2)."""

    name: str
    valid: bool
    status: str
    x_star: float  # VO2* for VT1, VCO2* for VT2
    y_star: float  # VCO2* for VT1, VE* for VT2
    power_w: float
    time_s: float
    slope1: float
    intercept1: float
    slope2: float
    intercept2: float
    x_range: tuple[float, float]
    split_x: float
    total_sse: float
    # Fit-window selection masks (length == smoothed.time_s.size)
    fit_window: tuple[float, float]
    in_window_mask: np.ndarray
    seg1_mask: np.ndarray
    seg2_mask: np.ndarray
    # Sample-size and autocorrelation diagnostics
    n_fit: int
    n_seg1: int
    n_seg2: int
    n_eff_seg1: float
    n_eff_seg2: float
    # Full 2x2 covariance propagation: Naive (i.i.d.) vs. Autocorrelation-adjusted (N_eff)
    x0: float
    se_naive_x: float
    se_adj_x: float
    dof_naive: float
    dof_adj: float
    ci_naive_x_low: float
    ci_naive_x_high: float
    ci_adj_x_low: float
    ci_adj_x_high: float
    se_naive_w: float
    se_adj_w: float
    ci_naive_w_low: float
    ci_naive_w_high: float
    ci_naive_width_w: float
    ci_adj_w_low: float
    ci_adj_w_high: float
    ci_adj_width_w: float
    ci_inflation_ratio: float
    cov1_naive: np.ndarray | None = None
    cov2_naive: np.ndarray | None = None
    cov1_adj: np.ndarray | None = None
    cov2_adj: np.ndarray | None = None


@dataclass(frozen=True)
class FatmaxResult:
    """Comparison of FATmax curve methods on a single smoothed test."""

    smoothed_peak_w: float
    smoothed_peak_g_h: float
    step_powers: np.ndarray
    step_fat_g_h: np.ndarray
    step_end_peak_w: float
    step_end_peak_g_h: float
    poly_order: int
    poly_coeffs: np.ndarray
    poly_grid_w: np.ndarray
    poly_grid_fat: np.ndarray
    poly_peak_w: float
    poly_peak_g_h: float
    zone_low_w: float
    zone_high_w: float
    zone_width_w: float
    zone_threshold_g_h: float
    valid_smoothed: bool
    valid_step_end: bool
    valid_poly: bool


@dataclass(frozen=True)
class SpiroMetricMCStats:
    """Monte Carlo summary statistics for one threshold or FATmax estimator."""

    label: str
    true_w: float
    samples_w: np.ndarray
    n_total: int
    n_valid: int
    n_failed: int
    mean_w: float
    median_w: float
    bias_w: float
    sd_w: float
    ci_95_low: float
    ci_95_high: float
    width_95_w: float
    failure_rate: float


@dataclass(frozen=True)
class SpiroMonteCarloResult:
    """Full Monte Carlo repeatability audit for VT1, VT2, and all FATmax curve methods."""

    n_sim: int
    smoothing_method: SmoothingMethod
    window_s: float
    poly_order: int
    vt1: SpiroMetricMCStats
    vt2: SpiroMetricMCStats
    fatmax: dict[FatmaxMethod, SpiroMetricMCStats]
    fatmax_zone_widths_w: np.ndarray
    seed: int | None = None


# ---------------------------------------------------------------------------
# Fast O(N) Optimal Piecewise 2-Line OLS Solver + Full Covariance Propagation
# ---------------------------------------------------------------------------


def _fit_optimal_piecewise_2line(
    x: np.ndarray,
    y: np.ndarray,
    min_frac: float = 0.15,
    min_slope_gain: float = 0.05,
) -> tuple[bool, str, float, float, float, float, float, float, float, float, int]:
    """Find optimal 2-segment piecewise OLS fit on sorted (x, y) enforcing m2 > m1.

    Uses prefix sums for exact O(N) evaluation of every split index.
    Returns: (valid, status, x_star, y_star, m1, b1, m2, b2, split_x, total_sse, k_best).
    """
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    n = xv.size
    if n < 12:
        return (False, "insufficient_points", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, -1)

    order = np.argsort(xv)
    xs = xv[order]
    ys = yv[order]
    x_min, x_max = float(xs[0]), float(xs[-1])

    px = np.concatenate([[0.0], np.cumsum(xs)])
    py = np.concatenate([[0.0], np.cumsum(ys)])
    pxx = np.concatenate([[0.0], np.cumsum(xs * xs)])
    pxy = np.concatenate([[0.0], np.cumsum(xs * ys)])
    pyy = np.concatenate([[0.0], np.cumsum(ys * ys)])

    k_min = max(6, int(np.floor(min_frac * n)))
    k_max = min(n - 6, int(np.ceil((1.0 - min_frac) * n)))
    if k_max <= k_min:
        return (False, "insufficient_points", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, -1)

    ks = np.arange(k_min, k_max + 1, dtype=int)

    n1 = ks.astype(float)
    sx1, sy1, sxx1, sxy1, syy1 = px[ks], py[ks], pxx[ks], pxy[ks], pyy[ks]
    varx1 = sxx1 - (sx1 * sx1) / n1
    covxy1 = sxy1 - (sx1 * sy1) / n1
    vary1 = syy1 - (sy1 * sy1) / n1

    n2 = (n - ks).astype(float)
    sx2 = px[n] - px[ks]
    sy2 = py[n] - py[ks]
    sxx2 = pxx[n] - pxx[ks]
    sxy2 = pxy[n] - pxy[ks]
    syy2 = pyy[n] - pyy[ks]
    varx2 = sxx2 - (sx2 * sx2) / n2
    covxy2 = sxy2 - (sx2 * sy2) / n2
    vary2 = syy2 - (sy2 * sy2) / n2

    valid_var = (varx1 > 1e-10) & (varx2 > 1e-10)
    m1 = np.where(valid_var, covxy1 / np.where(valid_var, varx1, 1.0), np.nan)
    b1 = (sy1 - m1 * sx1) / n1
    sse1 = np.maximum(0.0, vary1 - m1 * covxy1)

    m2 = np.where(valid_var, covxy2 / np.where(valid_var, varx2, 1.0), np.nan)
    b2 = (sy2 - m2 * sx2) / n2
    sse2 = np.maximum(0.0, vary2 - m2 * covxy2)

    dm = m2 - m1
    x_star = np.where(dm > min_slope_gain, (b1 - b2) / np.where(dm > min_slope_gain, dm, 1.0), np.nan)
    x_margin = 0.03 * (x_max - x_min)
    ok = (
        valid_var
        & (dm > min_slope_gain)
        & np.isfinite(x_star)
        & (x_star >= x_min + x_margin)
        & (x_star <= x_max - x_margin)
    )
    if not np.any(ok):
        return (False, "no_valid_upturn", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, -1)

    total_sse = np.where(ok, sse1 + sse2, np.inf)
    best_i = int(np.argmin(total_sse))
    k_best = int(ks[best_i])
    xs_star = float(x_star[best_i])
    m1_b, b1_b = float(m1[best_i]), float(b1[best_i])
    m2_b, b2_b = float(m2[best_i]), float(b2[best_i])
    ys_star = m1_b * xs_star + b1_b
    return (True, "ok", xs_star, ys_star, m1_b, b1_b, m2_b, b2_b, float(xs[k_best]), float(total_sse[best_i]), k_best)


def _fit_segment_ols_cov(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    x0: float,
    smooth_eff_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Fit OLS in centered coord u = x - x0; return (beta, cov_naive, cov_adj, n, n_eff)."""
    u = np.asarray(x, dtype=float) - float(x0)
    yv = np.asarray(y, dtype=float)
    tv = np.asarray(t, dtype=float)
    n = int(u.size)
    X = np.column_stack([u, np.ones(n, dtype=float)])
    XtX = X.T @ X
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X.T @ yv)
    resid = yv - X @ beta
    dof = max(1, n - 2)
    s2 = float(np.dot(resid, resid)) / dof
    cov_naive = 0.5 * s2 * (XtX_inv + XtX_inv.T)

    # Order residuals chronologically to quantify true time-series autocorrelation
    t_ord = np.argsort(tv)
    _, _, n_eff_resid = compute_autocorrelation_metrics(resid[t_ord])
    # Respect smoothing-induced correlation floor while also capturing OU drift / curvature
    if smooth_eff_frac < 0.98:
        n_eff_smooth = max(3.0, n * float(smooth_eff_frac))
        n_eff = float(np.clip(min(n_eff_resid, n_eff_smooth), 3.0, float(n)))
    else:
        n_eff = float(np.clip(n_eff_resid, 3.0, float(n)))

    inflation = float(n) / max(1.0, n_eff)
    cov_adj = cov_naive * inflation
    return beta, cov_naive, cov_adj, n, n_eff


def _propagate_intersection_cis(
    x_seg1: np.ndarray,
    y_seg1: np.ndarray,
    t_seg1: np.ndarray,
    x_seg2: np.ndarray,
    y_seg2: np.ndarray,
    t_seg2: np.ndarray,
    dp_dx: float,
    power_w: float,
    smooth_eff_frac: float,
) -> dict[str, object]:
    """Compute exact full-covariance Naive vs. Autocorrelation-adjusted 95% CIs for intersection."""
    x_all = np.concatenate([x_seg1, x_seg2])
    x0 = float(np.mean(x_all))

    beta1, cov1_naive, cov1_adj, n1, n_eff1 = _fit_segment_ols_cov(x_seg1, y_seg1, t_seg1, x0, smooth_eff_frac)
    beta2, cov2_naive, cov2_adj, n2, n_eff2 = _fit_segment_ols_cov(x_seg2, y_seg2, t_seg2, x0, smooth_eff_frac)

    dm = float(beta2[0] - beta1[0])
    u_star = float((beta1[1] - beta2[1]) / dm)
    x_star = x0 + u_star

    # Naive full-covariance delta method (treating all N points as independent)
    v1_naive = float(line_prediction_variance(u_star, cov1_naive)) / (dm ** 2)
    v2_naive = float(line_prediction_variance(u_star, cov2_naive)) / (dm ** 2)
    se_naive_x = float(np.sqrt(max(0.0, v1_naive + v2_naive)))
    dof_naive = welch_satterthwaite_dof(v1_naive, float(max(1, n1 - 2)), v2_naive, float(max(1, n2 - 2)))
    t_naive = float(stats.t.ppf(0.975, df=dof_naive)) if np.isfinite(dof_naive) and dof_naive > 0 else np.nan
    half_naive_x = float(t_naive * se_naive_x) if np.isfinite(t_naive) else np.nan

    # Autocorrelation-adjusted full-covariance delta method (using N_eff and dof_eff = N_eff - 2)
    v1_adj = float(line_prediction_variance(u_star, cov1_adj)) / (dm ** 2)
    v2_adj = float(line_prediction_variance(u_star, cov2_adj)) / (dm ** 2)
    se_adj_x = float(np.sqrt(max(0.0, v1_adj + v2_adj)))
    dof1_adj = max(1.0, n_eff1 - 2.0)
    dof2_adj = max(1.0, n_eff2 - 2.0)
    dof_adj = welch_satterthwaite_dof(v1_adj, dof1_adj, v2_adj, dof2_adj)
    t_adj = float(stats.t.ppf(0.975, df=dof_adj)) if np.isfinite(dof_adj) and dof_adj > 0 else np.nan
    half_adj_x = float(t_adj * se_adj_x) if np.isfinite(t_adj) else np.nan

    scale_w = abs(float(dp_dx))
    se_naive_w = scale_w * se_naive_x
    se_adj_w = scale_w * se_adj_x
    half_naive_w = scale_w * half_naive_x
    half_adj_w = scale_w * half_adj_x

    ci_naive_width_w = 2.0 * half_naive_w
    ci_adj_width_w = 2.0 * half_adj_w
    ratio = (ci_adj_width_w / ci_naive_width_w) if (np.isfinite(ci_naive_width_w) and ci_naive_width_w > 1e-12) else np.nan

    return {
        "x0": x0,
        "n_seg1": n1,
        "n_seg2": n2,
        "n_eff_seg1": n_eff1,
        "n_eff_seg2": n_eff2,
        "se_naive_x": se_naive_x,
        "se_adj_x": se_adj_x,
        "dof_naive": dof_naive,
        "dof_adj": dof_adj,
        "ci_naive_x_low": x_star - half_naive_x,
        "ci_naive_x_high": x_star + half_naive_x,
        "ci_adj_x_low": x_star - half_adj_x,
        "ci_adj_x_high": x_star + half_adj_x,
        "se_naive_w": se_naive_w,
        "se_adj_w": se_adj_w,
        "ci_naive_w_low": power_w - half_naive_w,
        "ci_naive_w_high": power_w + half_naive_w,
        "ci_naive_width_w": ci_naive_width_w,
        "ci_adj_w_low": power_w - half_adj_w,
        "ci_adj_w_high": power_w + half_adj_w,
        "ci_adj_width_w": ci_adj_width_w,
        "ci_inflation_ratio": ratio,
        "cov1_naive": cov1_naive,
        "cov2_naive": cov2_naive,
        "cov1_adj": cov1_adj,
        "cov2_adj": cov2_adj,
    }


def _failed_threshold(
    name: str,
    status: str,
    n_total: int,
    fit_window: tuple[float, float] = (np.nan, np.nan),
    in_window_mask: np.ndarray | None = None,
    x_range: tuple[float, float] = (np.nan, np.nan),
    x_star: float = np.nan,
    y_star: float = np.nan,
    power_w: float = np.nan,
    time_s: float = np.nan,
    slope1: float = np.nan,
    intercept1: float = np.nan,
    slope2: float = np.nan,
    intercept2: float = np.nan,
    split_x: float = np.nan,
    total_sse: float = np.nan,
) -> PiecewiseThresholdResult:
    empty = np.zeros(n_total, dtype=bool)
    mask_in = in_window_mask.copy() if in_window_mask is not None else empty
    return PiecewiseThresholdResult(
        name=name,
        valid=False,
        status=status,
        x_star=x_star,
        y_star=y_star,
        power_w=power_w,
        time_s=time_s,
        slope1=slope1,
        intercept1=intercept1,
        slope2=slope2,
        intercept2=intercept2,
        x_range=x_range,
        split_x=split_x,
        total_sse=total_sse,
        fit_window=fit_window,
        in_window_mask=mask_in,
        seg1_mask=empty,
        seg2_mask=empty,
        n_fit=int(np.sum(mask_in)),
        n_seg1=0,
        n_seg2=0,
        n_eff_seg1=np.nan,
        n_eff_seg2=np.nan,
        x0=np.nan,
        se_naive_x=np.nan,
        se_adj_x=np.nan,
        dof_naive=np.nan,
        dof_adj=np.nan,
        ci_naive_x_low=np.nan,
        ci_naive_x_high=np.nan,
        ci_adj_x_low=np.nan,
        ci_adj_x_high=np.nan,
        se_naive_w=np.nan,
        se_adj_w=np.nan,
        ci_naive_w_low=np.nan,
        ci_naive_w_high=np.nan,
        ci_naive_width_w=np.nan,
        ci_adj_w_low=np.nan,
        ci_adj_w_high=np.nan,
        ci_adj_width_w=np.nan,
        ci_inflation_ratio=np.nan,
    )


def _map_vo2_to_power_and_time(smoothed: SmoothedSpiroData, vo2_star: float) -> tuple[float, float, float]:
    """Map VO2 threshold (L/min) to (Power W, Time s, local dP/dVO2)."""
    active = smoothed.step_idx >= 0
    vo2_a = smoothed.vo2[active]
    p_a = smoothed.power_cont_w[active]
    t_a = smoothed.time_s[active]
    if vo2_a.size < 5:
        return np.nan, np.nan, np.nan
    deg = 2 if vo2_a.size >= 25 else 1
    coef_p = np.polyfit(vo2_a, p_a, deg)
    coef_t = np.polyfit(vo2_a, t_a, deg)
    dp_dvo2 = float(np.polyval(np.polyder(coef_p), vo2_star))
    return float(np.polyval(coef_p, vo2_star)), float(np.polyval(coef_t, vo2_star)), dp_dvo2


def _map_vco2_to_power_and_time(smoothed: SmoothedSpiroData, vco2_star: float) -> tuple[float, float, float]:
    """Map VCO2 threshold (L/min) to (Power W, Time s, local dP/dVCO2)."""
    active = smoothed.step_idx >= 0
    vc_a = smoothed.vco2[active]
    p_a = smoothed.power_cont_w[active]
    t_a = smoothed.time_s[active]
    if vc_a.size < 8:
        return np.nan, np.nan, np.nan

    vc_floor = float(np.min(vc_a) + 0.25 * (np.max(vc_a) - np.min(vc_a)))
    upper = vc_a >= vc_floor
    if np.sum(upper) < 8:
        upper = np.ones_like(vc_a, dtype=bool)
    deg = 2 if np.sum(upper) >= 15 else 1
    coef_p = np.polyfit(vc_a[upper], p_a[upper], deg)
    coef_t = np.polyfit(vc_a[upper], t_a[upper], deg)
    dp_dvco2 = float(np.polyval(np.polyder(coef_p), vco2_star))
    return float(np.polyval(coef_p, vco2_star)), float(np.polyval(coef_t, vco2_star)), dp_dvco2


# ---------------------------------------------------------------------------
# Default Fit-Window Helpers (MetaMax-style exclusion of rest & RC tail)
# ---------------------------------------------------------------------------


def default_vt1_fit_window(smoothed: SmoothedSpiroData) -> tuple[float, float]:
    """Compute default V-Slope VO2 fit window excluding rest, early warm-in, and post-VT2 RC tail."""
    active = smoothed.step_idx >= 0
    if np.sum(active) < 12:
        return float(np.min(smoothed.vo2)), float(np.max(smoothed.vo2))

    t_ex = smoothed.time_s[active]
    vo2_ex = smoothed.vo2[active]
    rer_ex = smoothed.rer[active]

    # Exclude first 45 s of exercise warm-in kinetics (rest -> first step)
    warm_cut = t_ex[0] + min(45.0, 0.08 * (t_ex[-1] - t_ex[0]))
    after_warm = t_ex >= warm_cut
    vo2_lo = float(np.quantile(vo2_ex[after_warm], 0.02)) if np.any(after_warm) else float(np.min(vo2_ex))
    vo2_max_all = float(np.max(vo2_ex))
    span = max(0.2, vo2_max_all - vo2_lo)

    # Beaver et al. (1986) / MetaSoft rule: exclude upper hyperventilation/RC tail (RER > 1.04)
    # where non-metabolic CO2 blow-off creates a 3rd steeper slope above VT2.
    high_rer = (rer_ex >= 1.04) & (vo2_ex >= vo2_lo + 0.45 * span)
    if np.sum(high_rer) >= 5:
        vo2_rc_start = float(np.quantile(vo2_ex[high_rer], 0.10))
        vo2_hi = float(np.clip(vo2_rc_start, vo2_lo + 0.55 * span, vo2_max_all))
    else:
        vo2_hi = vo2_max_all
    return round(vo2_lo, 2), round(vo2_hi, 2)


def default_vt2_fit_window(
    smoothed: SmoothedSpiroData,
    vt1_result: PiecewiseThresholdResult | None = None,
) -> tuple[float, float]:
    """Compute default VE vs. VCO2 fit window starting near VT1 up to peak VCO2."""
    active = smoothed.step_idx >= 0
    if np.sum(active) < 12:
        return float(np.min(smoothed.vco2)), float(np.max(smoothed.vco2))

    vc_ex = smoothed.vco2[active]
    vc_min_all = float(np.min(vc_ex))
    vc_max_all = float(np.max(vc_ex))
    span = max(0.2, vc_max_all - vc_min_all)

    if vt1_result is not None and vt1_result.valid and np.isfinite(vt1_result.y_star):
        vc_lo = max(vc_min_all + 0.12 * span, vt1_result.y_star - 0.65)
        vc_lo = min(vc_lo, vc_max_all - 0.35 * span)
    else:
        vc_lo = vc_min_all + 0.22 * span

    return round(float(vc_lo), 2), round(float(vc_max_all), 2)


# ---------------------------------------------------------------------------
# VT1 & VT2 Detectors
# ---------------------------------------------------------------------------


def detect_vt1_vslope(
    smoothed: SmoothedSpiroData,
    vo2_min: float | None = None,
    vo2_max: float | None = None,
) -> PiecewiseThresholdResult:
    """Detect VT1 via piecewise 2-line V-Slope regression with explicit fit window & full-cov CIs."""
    n_total = smoothed.time_s.size
    active = smoothed.step_idx >= 0
    if np.sum(active) < 15:
        return _failed_threshold("VT1 (V-Slope)", "insufficient_points", n_total)

    def_lo, def_hi = default_vt1_fit_window(smoothed)
    lo = float(def_lo if vo2_min is None else vo2_min)
    hi = float(def_hi if vo2_max is None else vo2_max)
    if hi <= lo + 0.15:
        return _failed_threshold("VT1 (V-Slope)", "invalid_window", n_total, fit_window=(lo, hi))

    in_window = active & (smoothed.vo2 >= lo) & (smoothed.vo2 <= hi)
    if np.sum(in_window) < 14:
        return _failed_threshold("VT1 (V-Slope)", "insufficient_points", n_total, fit_window=(lo, hi), in_window_mask=in_window)

    vo2_fit = smoothed.vo2[in_window]
    vco2_fit = smoothed.vco2[in_window]
    t_fit = smoothed.time_s[in_window]

    ok, status, x_star, y_star, m1, b1, m2, b2, split_x, sse, k_best = _fit_optimal_piecewise_2line(
        vo2_fit, vco2_fit, min_frac=0.18, min_slope_gain=0.05
    )
    x_rng = (float(np.min(vo2_fit)), float(np.max(vo2_fit)))
    if not ok:
        return _failed_threshold(
            "VT1 (V-Slope)",
            status,
            n_total,
            fit_window=(lo, hi),
            in_window_mask=in_window,
            x_range=x_rng,
            slope1=m1,
            intercept1=b1,
            slope2=m2,
            intercept2=b2,
            split_x=split_x,
            total_sse=sse,
        )

    p_vt1, t_vt1, dp_dvo2 = _map_vo2_to_power_and_time(smoothed, x_star)
    p_min = float(np.min(smoothed.power_w[active]))
    p_max = float(np.max(smoothed.power_w[active]))
    if not (p_min - 15.0 <= p_vt1 <= p_max + 15.0):
        return _failed_threshold(
            "VT1 (V-Slope)",
            "out_of_bounds",
            n_total,
            fit_window=(lo, hi),
            in_window_mask=in_window,
            x_range=x_rng,
            x_star=x_star,
            y_star=y_star,
            power_w=p_vt1,
            time_s=t_vt1,
            slope1=m1,
            intercept1=b1,
            slope2=m2,
            intercept2=b2,
            split_x=split_x,
            total_sse=sse,
        )

    # Exact segment membership masks matching the sorted optimal split index k_best
    win_indices = np.flatnonzero(in_window)
    order = np.argsort(vo2_fit)
    idx_seg1 = win_indices[order[:k_best]]
    idx_seg2 = win_indices[order[k_best:]]
    seg1_mask = np.zeros(n_total, dtype=bool)
    seg2_mask = np.zeros(n_total, dtype=bool)
    seg1_mask[idx_seg1] = True
    seg2_mask[idx_seg2] = True

    smooth_eff_frac = smoothed.diagnostics.n_eff / max(1.0, float(smoothed.diagnostics.n_raw))
    ci = _propagate_intersection_cis(
        smoothed.vo2[seg1_mask],
        smoothed.vco2[seg1_mask],
        smoothed.time_s[seg1_mask],
        smoothed.vo2[seg2_mask],
        smoothed.vco2[seg2_mask],
        smoothed.time_s[seg2_mask],
        dp_dx=dp_dvo2,
        power_w=p_vt1,
        smooth_eff_frac=smooth_eff_frac,
    )

    return PiecewiseThresholdResult(
        name="VT1 (V-Slope)",
        valid=True,
        status="ok",
        x_star=x_star,
        y_star=y_star,
        power_w=p_vt1,
        time_s=t_vt1,
        slope1=m1,
        intercept1=b1,
        slope2=m2,
        intercept2=b2,
        x_range=x_rng,
        split_x=split_x,
        total_sse=sse,
        fit_window=(lo, hi),
        in_window_mask=in_window,
        seg1_mask=seg1_mask,
        seg2_mask=seg2_mask,
        n_fit=int(np.sum(in_window)),
        n_seg1=int(ci["n_seg1"]),
        n_seg2=int(ci["n_seg2"]),
        n_eff_seg1=float(ci["n_eff_seg1"]),
        n_eff_seg2=float(ci["n_eff_seg2"]),
        x0=float(ci["x0"]),
        se_naive_x=float(ci["se_naive_x"]),
        se_adj_x=float(ci["se_adj_x"]),
        dof_naive=float(ci["dof_naive"]),
        dof_adj=float(ci["dof_adj"]),
        ci_naive_x_low=float(ci["ci_naive_x_low"]),
        ci_naive_x_high=float(ci["ci_naive_x_high"]),
        ci_adj_x_low=float(ci["ci_adj_x_low"]),
        ci_adj_x_high=float(ci["ci_adj_x_high"]),
        se_naive_w=float(ci["se_naive_w"]),
        se_adj_w=float(ci["se_adj_w"]),
        ci_naive_w_low=float(ci["ci_naive_w_low"]),
        ci_naive_w_high=float(ci["ci_naive_w_high"]),
        ci_naive_width_w=float(ci["ci_naive_width_w"]),
        ci_adj_w_low=float(ci["ci_adj_w_low"]),
        ci_adj_w_high=float(ci["ci_adj_w_high"]),
        ci_adj_width_w=float(ci["ci_adj_width_w"]),
        ci_inflation_ratio=float(ci["ci_inflation_ratio"]),
        cov1_naive=ci["cov1_naive"],  # type: ignore[arg-type]
        cov2_naive=ci["cov2_naive"],  # type: ignore[arg-type]
        cov1_adj=ci["cov1_adj"],      # type: ignore[arg-type]
        cov2_adj=ci["cov2_adj"],      # type: ignore[arg-type]
    )


def detect_vt2_ve_vco2(
    smoothed: SmoothedSpiroData,
    vt1_result: PiecewiseThresholdResult | None = None,
    vco2_min: float | None = None,
    vco2_max: float | None = None,
) -> PiecewiseThresholdResult:
    """Detect VT2 via piecewise 2-line VE vs. VCO2 regression with explicit fit window & full-cov CIs."""
    n_total = smoothed.time_s.size
    active = smoothed.step_idx >= 0
    if np.sum(active) < 15:
        return _failed_threshold("VT2 (VE vs. VCO2)", "insufficient_points", n_total)

    def_lo, def_hi = default_vt2_fit_window(smoothed, vt1_result=vt1_result)
    lo = float(def_lo if vco2_min is None else vco2_min)
    hi = float(def_hi if vco2_max is None else vco2_max)
    if hi <= lo + 0.20:
        return _failed_threshold("VT2 (VE vs. VCO2)", "invalid_window", n_total, fit_window=(lo, hi))

    in_window = active & (smoothed.vco2 >= lo) & (smoothed.vco2 <= hi)
    if np.sum(in_window) < 14:
        return _failed_threshold("VT2 (VE vs. VCO2)", "insufficient_points", n_total, fit_window=(lo, hi), in_window_mask=in_window)

    vc_fit = smoothed.vco2[in_window]
    ve_fit = smoothed.ve[in_window]

    ok, status, x_star, y_star, m1, b1, m2, b2, split_x, sse, k_best = _fit_optimal_piecewise_2line(
        vc_fit, ve_fit, min_frac=0.14, min_slope_gain=3.0
    )
    x_rng = (float(np.min(vc_fit)), float(np.max(vc_fit)))
    if not ok:
        return _failed_threshold(
            "VT2 (VE vs. VCO2)",
            status,
            n_total,
            fit_window=(lo, hi),
            in_window_mask=in_window,
            x_range=x_rng,
            slope1=m1,
            intercept1=b1,
            slope2=m2,
            intercept2=b2,
            split_x=split_x,
            total_sse=sse,
        )

    p_vt2, t_vt2, dp_dvco2 = _map_vco2_to_power_and_time(smoothed, x_star)
    p_min = float(np.min(smoothed.power_w[active]))
    p_max = float(np.max(smoothed.power_w[active]))
    if not (p_min <= p_vt2 <= p_max + 20.0):
        return _failed_threshold(
            "VT2 (VE vs. VCO2)",
            "out_of_bounds",
            n_total,
            fit_window=(lo, hi),
            in_window_mask=in_window,
            x_range=x_rng,
            x_star=x_star,
            y_star=y_star,
            power_w=p_vt2,
            time_s=t_vt2,
            slope1=m1,
            intercept1=b1,
            slope2=m2,
            intercept2=b2,
            split_x=split_x,
            total_sse=sse,
        )

    win_indices = np.flatnonzero(in_window)
    order = np.argsort(vc_fit)
    idx_seg1 = win_indices[order[:k_best]]
    idx_seg2 = win_indices[order[k_best:]]
    seg1_mask = np.zeros(n_total, dtype=bool)
    seg2_mask = np.zeros(n_total, dtype=bool)
    seg1_mask[idx_seg1] = True
    seg2_mask[idx_seg2] = True

    smooth_eff_frac = smoothed.diagnostics.n_eff / max(1.0, float(smoothed.diagnostics.n_raw))
    ci = _propagate_intersection_cis(
        smoothed.vco2[seg1_mask],
        smoothed.ve[seg1_mask],
        smoothed.time_s[seg1_mask],
        smoothed.vco2[seg2_mask],
        smoothed.ve[seg2_mask],
        smoothed.time_s[seg2_mask],
        dp_dx=dp_dvco2,
        power_w=p_vt2,
        smooth_eff_frac=smooth_eff_frac,
    )

    return PiecewiseThresholdResult(
        name="VT2 (VE vs. VCO2)",
        valid=True,
        status="ok",
        x_star=x_star,
        y_star=y_star,
        power_w=p_vt2,
        time_s=t_vt2,
        slope1=m1,
        intercept1=b1,
        slope2=m2,
        intercept2=b2,
        x_range=x_rng,
        split_x=split_x,
        total_sse=sse,
        fit_window=(lo, hi),
        in_window_mask=in_window,
        seg1_mask=seg1_mask,
        seg2_mask=seg2_mask,
        n_fit=int(np.sum(in_window)),
        n_seg1=int(ci["n_seg1"]),
        n_seg2=int(ci["n_seg2"]),
        n_eff_seg1=float(ci["n_eff_seg1"]),
        n_eff_seg2=float(ci["n_eff_seg2"]),
        x0=float(ci["x0"]),
        se_naive_x=float(ci["se_naive_x"]),
        se_adj_x=float(ci["se_adj_x"]),
        dof_naive=float(ci["dof_naive"]),
        dof_adj=float(ci["dof_adj"]),
        ci_naive_x_low=float(ci["ci_naive_x_low"]),
        ci_naive_x_high=float(ci["ci_naive_x_high"]),
        ci_adj_x_low=float(ci["ci_adj_x_low"]),
        ci_adj_x_high=float(ci["ci_adj_x_high"]),
        se_naive_w=float(ci["se_naive_w"]),
        se_adj_w=float(ci["se_adj_w"]),
        ci_naive_w_low=float(ci["ci_naive_w_low"]),
        ci_naive_w_high=float(ci["ci_naive_w_high"]),
        ci_naive_width_w=float(ci["ci_naive_width_w"]),
        ci_adj_w_low=float(ci["ci_adj_w_low"]),
        ci_adj_w_high=float(ci["ci_adj_w_high"]),
        ci_adj_width_w=float(ci["ci_adj_width_w"]),
        ci_inflation_ratio=float(ci["ci_inflation_ratio"]),
        cov1_naive=ci["cov1_naive"],  # type: ignore[arg-type]
        cov2_naive=ci["cov2_naive"],  # type: ignore[arg-type]
        cov1_adj=ci["cov1_adj"],      # type: ignore[arg-type]
        cov2_adj=ci["cov2_adj"],      # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# FATmax Curve-Method Comparison
# ---------------------------------------------------------------------------


def detect_fatmax_all(
    data: SpiroTestData,
    smoothed: SmoothedSpiroData,
    poly_order: int = 3,
    step_end_window_s: float = 60.0,
    zone_fraction: float = 0.90,
) -> FatmaxResult:
    """Compute FATmax using all selectable curve methods + >=90% Fatmax zone."""
    proto = data.protocol
    active = smoothed.step_idx >= 0
    p_cont_a = smoothed.power_cont_w[active]
    fat_a = smoothed.fat_g_h[active]
    p_min = float(proto.start_power_w)
    p_max = float(proto.step_powers[-1])

    # 1. Direct peak of smoothed Fat(t) curve
    if fat_a.size > 0 and float(np.max(fat_a)) > 0.5:
        idx_pk = int(np.argmax(fat_a))
        sm_pk_w = float(p_cont_a[idx_pk])
        sm_pk_g = float(fat_a[idx_pk])
        valid_sm = True
    else:
        sm_pk_w, sm_pk_g, valid_sm = np.nan, 0.0, False

    # 2. Step-end average peak (final 60 s or half-step of each step)
    eff_win = min(float(step_end_window_s), 0.5 * proto.step_duration_s)
    step_powers = proto.step_powers.copy()
    step_fat = np.full(proto.n_steps, np.nan, dtype=float)
    for j in range(proto.n_steps):
        t_step_end = proto.rest_baseline_s + (j + 1) * proto.step_duration_s
        t_win_start = t_step_end - eff_win
        m = (data.time_s >= t_win_start) & (data.time_s <= t_step_end)
        if np.any(m):
            vo2_m = float(np.mean(data.vo2_obs[m]))
            vco2_m = float(np.mean(data.vco2_obs[m]))
            fat_m, _ = compute_fat_cho(vo2_m, vco2_m)
            step_fat[j] = float(fat_m)

    valid_steps = np.isfinite(step_fat)
    if np.any(valid_steps) and float(np.nanmax(step_fat)) > 0.5:
        j_pk = int(np.nanargmax(step_fat))
        se_pk_w = float(step_powers[j_pk])
        se_pk_g = float(step_fat[j_pk])
        valid_se = True
    else:
        se_pk_w, se_pk_g, valid_se = np.nan, 0.0, False

    # 3. 2nd or 3rd order polynomial fit to Fat(P) using equal-weight step means
    order = int(np.clip(poly_order, 2, 3))
    poly_grid_w = np.linspace(p_min, p_max, 250)
    sm_step_fat = np.full(proto.n_steps, np.nan, dtype=float)
    for j in range(proto.n_steps):
        m_step = smoothed.step_idx == j
        if np.any(m_step):
            t_cut = proto.rest_baseline_s + j * proto.step_duration_s + (proto.step_duration_s / 3.0)
            m_late = m_step & (smoothed.time_s >= t_cut)
            use = m_late if np.any(m_late) else m_step
            sm_step_fat[j] = float(np.mean(smoothed.fat_g_h[use]))

    valid_s = np.isfinite(sm_step_fat)
    pos_mask = valid_s & (sm_step_fat > 0.5)
    if np.sum(pos_mask) >= order + 1:
        fit_mask = pos_mask
    elif np.any(pos_mask):
        last_pos = int(np.flatnonzero(pos_mask)[-1])
        end_idx = min(proto.n_steps - 1, last_pos + 1)
        fit_mask = valid_s & (np.arange(proto.n_steps) <= end_idx)
    else:
        fit_mask = valid_s

    if np.sum(fit_mask) >= order + 1 and float(np.nanmax(sm_step_fat[fit_mask])) > 0.5:
        p_fit = step_powers[fit_mask]
        f_fit = sm_step_fat[fit_mask]
        p_fit_hi = float(np.max(p_fit))
        p_mean = float(np.mean(p_fit))
        p_scale = max(1.0, float(np.std(p_fit)))
        z_fit = (p_fit - p_mean) / p_scale
        coeffs_z = np.polyfit(z_fit, f_fit, order)
        z_grid = (poly_grid_w - p_mean) / p_scale
        # Allow the right descending tail to smoothly reach 0, then stay clamped at 0 above VT2
        raw_poly = np.where(poly_grid_w <= p_fit_hi + proto.step_increment_w, np.polyval(coeffs_z, z_grid), 0.0)
        poly_grid_fat = np.maximum(0.0, raw_poly)
        # Once poly hits zero to the right of the fitted peak, keep it strictly 0 (no cubic rebound)
        d_coeffs = np.polyder(coeffs_z)
        roots = np.roots(d_coeffs)
        real_roots = roots[np.abs(roots.imag) < 1e-7].real
        cand_p = [p_min, p_fit_hi]
        for rz in real_roots:
            rp = float(rz * p_scale + p_mean)
            if p_min <= rp <= p_fit_hi:
                cand_p.append(rp)
        cand_vals = [max(0.0, float(np.polyval(coeffs_z, (cp - p_mean) / p_scale))) for cp in cand_p]
        best_c = int(np.argmax(cand_vals))
        poly_pk_w = float(cand_p[best_c])
        poly_pk_g = float(cand_vals[best_c])
        zero_after_pk = np.flatnonzero((poly_grid_w > poly_pk_w) & (poly_grid_fat <= 1e-9))
        if zero_after_pk.size > 0:
            poly_grid_fat[zero_after_pk[0]:] = 0.0
        valid_poly = poly_pk_g > 0.5
        coeffs_unscaled = np.polyfit(p_fit, f_fit, order)
    else:
        coeffs_unscaled = np.zeros(order + 1, dtype=float)
        poly_grid_fat = np.zeros_like(poly_grid_w)
        poly_pk_w, poly_pk_g, valid_poly = np.nan, 0.0, False

    # 4. Fatmax Zone (>= 90% of polynomial peak, falling back to smoothed curve)
    if valid_poly:
        z_thresh = zone_fraction * poly_pk_g
        in_zone = poly_grid_fat >= z_thresh
        if np.any(in_zone):
            z_lo = float(poly_grid_w[in_zone][0])
            z_hi = float(poly_grid_w[in_zone][-1])
            z_width = max(0.0, z_hi - z_lo)
        else:
            z_lo, z_hi, z_width = np.nan, np.nan, 0.0
    elif valid_sm:
        z_thresh = zone_fraction * sm_pk_g
        in_zone = fat_a >= z_thresh
        if np.any(in_zone):
            z_lo = float(np.min(p_cont_a[in_zone]))
            z_hi = float(np.max(p_cont_a[in_zone]))
            z_width = max(0.0, z_hi - z_lo)
        else:
            z_lo, z_hi, z_width = np.nan, np.nan, 0.0
    else:
        z_thresh, z_lo, z_hi, z_width = 0.0, np.nan, np.nan, 0.0

    return FatmaxResult(
        smoothed_peak_w=sm_pk_w,
        smoothed_peak_g_h=sm_pk_g,
        step_powers=step_powers,
        step_fat_g_h=step_fat,
        step_end_peak_w=se_pk_w,
        step_end_peak_g_h=se_pk_g,
        poly_order=order,
        poly_coeffs=coeffs_unscaled,
        poly_grid_w=poly_grid_w,
        poly_grid_fat=poly_grid_fat,
        poly_peak_w=poly_pk_w,
        poly_peak_g_h=poly_pk_g,
        zone_low_w=z_lo,
        zone_high_w=z_hi,
        zone_width_w=z_width,
        zone_threshold_g_h=z_thresh,
        valid_smoothed=valid_sm,
        valid_step_end=valid_se,
        valid_poly=valid_poly,
    )


# ---------------------------------------------------------------------------
# Smoothing-Window Sensitivity Comparison (Single Test)
# ---------------------------------------------------------------------------


def compare_smoothing_windows_on_thresholds(
    data: SpiroTestData,
    configs: list[tuple[SmoothingMethod, float]] | None = None,
    poly_order: int = 3,
) -> list[dict[str, float | str]]:
    """Run VT1, VT2 (with Naive vs. Adjusted CI widths), and FATmax across smoothing windows."""
    if configs is None:
        configs = [
            ("raw", 0.0),
            ("trailing_ma", 10.0),
            ("trailing_ma", 20.0),
            ("trailing_ma", 30.0),
            ("trailing_ma", 45.0),
            ("centered_ma", 30.0),
            ("savgol", 30.0),
        ]
    rows: list[dict[str, float | str]] = []
    for method, win_s in configs:
        sm = apply_spiro_smoothing(data, method=method, window_s=win_s)
        vt1 = detect_vt1_vslope(sm)
        vt2 = detect_vt2_ve_vco2(sm, vt1_result=vt1)
        fm = detect_fatmax_all(data, sm, poly_order=poly_order)
        rows.append(
            {
                "Setting": sm.diagnostics.label,
                "Lag (s)": round(sm.diagnostics.lag_s, 1),
                "N_eff": round(sm.diagnostics.n_eff, 1),
                "VT1 (W)": round(vt1.power_w, 1) if vt1.valid else np.nan,
                "VT1 Naive CI (W)": round(vt1.ci_naive_width_w, 1) if vt1.valid else np.nan,
                "VT1 Adj CI (W)": round(vt1.ci_adj_width_w, 1) if vt1.valid else np.nan,
                "VT2 (W)": round(vt2.power_w, 1) if vt2.valid else np.nan,
                "VT2 Naive CI (W)": round(vt2.ci_naive_width_w, 1) if vt2.valid else np.nan,
                "VT2 Adj CI (W)": round(vt2.ci_adj_width_w, 1) if vt2.valid else np.nan,
                "FATmax Poly (W)": round(fm.poly_peak_w, 1) if fm.valid_poly else np.nan,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Monte Carlo Repeatability Engine
# ---------------------------------------------------------------------------


def _summarize_mc_samples(label: str, true_w: float, samples: list[float], n_total: int) -> SpiroMetricMCStats:
    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    n_valid = int(arr.size)
    n_failed = n_total - n_valid
    if n_valid == 0:
        return SpiroMetricMCStats(
            label=label,
            true_w=float(true_w),
            samples_w=arr,
            n_total=n_total,
            n_valid=0,
            n_failed=n_failed,
            mean_w=np.nan,
            median_w=np.nan,
            bias_w=np.nan,
            sd_w=np.nan,
            ci_95_low=np.nan,
            ci_95_high=np.nan,
            width_95_w=np.nan,
            failure_rate=1.0,
        )
    mean_w = float(np.mean(arr))
    median_w = float(np.median(arr))
    sd_w = float(np.std(arr, ddof=1)) if n_valid > 1 else 0.0
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return SpiroMetricMCStats(
        label=label,
        true_w=float(true_w),
        samples_w=arr,
        n_total=n_total,
        n_valid=n_valid,
        n_failed=n_failed,
        mean_w=mean_w,
        median_w=median_w,
        bias_w=mean_w - float(true_w),
        sd_w=sd_w,
        ci_95_low=float(lo),
        ci_95_high=float(hi),
        width_95_w=float(hi - lo),
        failure_rate=n_failed / n_total,
    )


def monte_carlo_spiro(
    protocol: SpiroStepProtocol,
    athlete: SpiroAthleteProfile,
    noise: SpiroNoiseModel,
    smoothing_method: SmoothingMethod = "trailing_ma",
    window_s: float = 30.0,
    poly_order: int = 3,
    n_sim: int = 200,
    seed: int | None = None,
) -> SpiroMonteCarloResult:
    """Re-simulate n_sim independent noisy spiroergometry tests and audit VT1, VT2 & FATmax."""
    if n_sim < 10:
        raise ValueError("n_sim must be >= 10.")
    rng = np.random.default_rng(seed)

    vt1_vals: list[float] = []
    vt2_vals: list[float] = []
    fm_vals: dict[FatmaxMethod, list[float]] = {
        "smoothed_peak": [],
        "step_end_avg": [],
        "poly_fit": [],
    }
    zone_widths: list[float] = []

    fatmax_true_w, _ = athlete.fatmax_true(
        p_min=float(protocol.start_power_w),
        p_max=float(protocol.step_powers[-1]),
    )

    for _ in range(n_sim):
        sim = simulate_spiro_test(protocol=protocol, athlete=athlete, noise=noise, rng=rng)
        sm = apply_spiro_smoothing(sim, method=smoothing_method, window_s=window_s)
        vt1 = detect_vt1_vslope(sm)
        vt2 = detect_vt2_ve_vco2(sm, vt1_result=vt1)
        fm = detect_fatmax_all(sim, sm, poly_order=poly_order)

        if vt1.valid:
            vt1_vals.append(vt1.power_w)
        if vt2.valid:
            vt2_vals.append(vt2.power_w)
        if fm.valid_smoothed:
            fm_vals["smoothed_peak"].append(fm.smoothed_peak_w)
        if fm.valid_step_end:
            fm_vals["step_end_avg"].append(fm.step_end_peak_w)
        if fm.valid_poly:
            fm_vals["poly_fit"].append(fm.poly_peak_w)
        if np.isfinite(fm.zone_width_w) and fm.zone_width_w > 0:
            zone_widths.append(fm.zone_width_w)

    return SpiroMonteCarloResult(
        n_sim=int(n_sim),
        smoothing_method=smoothing_method,
        window_s=float(window_s),
        poly_order=int(poly_order),
        vt1=_summarize_mc_samples("VT1 (V-Slope)", athlete.vt1_true_w, vt1_vals, n_sim),
        vt2=_summarize_mc_samples("VT2 (VE vs. VCO2)", athlete.vt2_true_w, vt2_vals, n_sim),
        fatmax={
            m: _summarize_mc_samples(FATMAX_METHOD_LABELS[m], fatmax_true_w, fm_vals[m], n_sim)
            for m in ("smoothed_peak", "step_end_avg", "poly_fit")
        },
        fatmax_zone_widths_w=np.asarray(zone_widths, dtype=float),
        seed=seed,
    )
