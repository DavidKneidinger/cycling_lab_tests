"""Module 2: Time-Based Spiroergometry Smoothing Lab & Autocorrelation Diagnostics.

Implements variable-rate breath-by-breath smoothing methods:
    - "raw"         : Unsmoothed breath-by-breath signal
    - "trailing_ma" : Time-based trailing moving average [t - W, t] (standard lab default)
    - "centered_ma" : Time-based centered moving average [t - W/2, t + W/2]
    - "savgol"      : Savitzky-Golay filter on a 1 s resampled grid (order 2 or 3)

Also computes live statistical diagnostics:
    - Phase / time lag (s) and equivalent power shift (W) on rising steps
    - Lag-1 autocorrelation rho_1 of residuals
    - Effective independent sample size N_eff (Bartlett autocorrelation time) vs. naive N
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import savgol_filter

from core.spiro_generator import SpiroTestData

SmoothingMethod = Literal["raw", "trailing_ma", "centered_ma", "savgol"]

SMOOTHING_METHOD_LABELS: dict[SmoothingMethod, str] = {
    "raw": "Raw (Breath-by-Breath)",
    "trailing_ma": "Trailing Moving Average",
    "centered_ma": "Centered Moving Average",
    "savgol": "Savitzky–Golay Filter",
}


@dataclass(frozen=True)
class SmoothingDiagnostics:
    """Statistical & signal-processing diagnostics induced by a smoothing setting."""

    method: SmoothingMethod
    label: str
    window_s: float
    poly_order: int
    n_raw: int
    lag_s: float
    power_shift_w: float
    rho1: float
    n_eff_ar1: float
    n_eff: float
    inflation_factor: float  # sqrt(N / N_eff): naive CI shrinkage factor


@dataclass(frozen=True)
class SmoothedSpiroData:
    """Smoothed 3-gas signals, end-tidal pressures, and derived ventilatory/metabolic ratios."""

    time_s: np.ndarray
    power_w: np.ndarray
    power_cont_w: np.ndarray
    step_idx: np.ndarray
    vo2: np.ndarray
    vco2: np.ndarray
    ve: np.ndarray
    peto2: np.ndarray
    petco2: np.ndarray
    rer: np.ndarray
    exco2: np.ndarray
    ve_vo2: np.ndarray
    ve_vco2: np.ndarray
    fat_g_h: np.ndarray
    cho_g_h: np.ndarray
    diagnostics: SmoothingDiagnostics


def smooth_time_series(
    time_s: np.ndarray,
    values: np.ndarray,
    method: SmoothingMethod = "trailing_ma",
    window_s: float = 30.0,
    poly_order: int = 2,
) -> np.ndarray:
    """Smooth an irregularly-sampled breath-by-breath time series using exact time windows."""
    t = np.asarray(time_s, dtype=float)
    y = np.asarray(values, dtype=float)
    n = t.size
    if n == 0 or method == "raw" or window_s <= 0.0:
        return y.copy()

    if method in ("trailing_ma", "centered_ma"):
        if method == "trailing_ma":
            left = np.searchsorted(t, t - window_s, side="left")
            right = np.arange(n, dtype=int) + 1
        else:
            half = 0.5 * window_s
            left = np.searchsorted(t, t - half, side="left")
            right = np.searchsorted(t, t + half, side="right")
            # Guarantee every point includes at least itself
            right = np.maximum(right, left + 1)

        csum = np.empty(n + 1, dtype=float)
        csum[0] = 0.0
        np.cumsum(y, out=csum[1:])
        counts = np.maximum(1, right - left)
        return (csum[right] - csum[left]) / counts

    if method == "savgol":
        t_start, t_end = float(t[0]), float(t[-1])
        n_sec = int(np.floor(t_end - t_start)) + 1
        if n_sec < 5:
            return y.copy()
        t_grid = np.linspace(t_start, t_end, n_sec)
        y_grid = np.interp(t_grid, t, y)
        win = int(round(window_s))
        if win % 2 == 0:
            win += 1
        order = int(np.clip(poly_order, 2, 3))
        win = max(order + 2 + ((order + 1) % 2), win)
        if win % 2 == 0:
            win += 1
        if win > n_sec:
            win = n_sec if n_sec % 2 == 1 else n_sec - 1
        if win <= order:
            return y.copy()
        y_filt = savgol_filter(y_grid, window_length=win, polyorder=order, mode="interp")
        return np.interp(t, t_grid, y_filt)

    raise ValueError(f"Unknown smoothing method: {method!r}")


def _estimate_phase_lag_s(
    time_s: np.ndarray,
    clean_signal: np.ndarray,
    method: SmoothingMethod,
    window_s: float,
    poly_order: int,
) -> float:
    """Measure effective phase/time lag (s) induced by the smoother on a rising clean signal."""
    if method == "raw" or window_s <= 0.0:
        return 0.0

    # Smooth a clean unit-slope ramp r(t) = t over the exact breath timestamps;
    # the average lag t - smooth(t) on the interior [t0 + W, t_end - W] is the
    # exact group delay of the time-window filter on rising steps!
    ramp_smooth = smooth_time_series(time_s, time_s, method=method, window_s=window_s, poly_order=poly_order)
    t_lo = float(time_s[0]) + window_s
    t_hi = float(time_s[-1]) - window_s
    mask = (time_s >= t_lo) & (time_s <= t_hi)
    if np.sum(mask) < 5:
        mask = np.ones_like(time_s, dtype=bool)
    lag = float(np.mean(time_s[mask] - ramp_smooth[mask]))
    # Guard tiny numerical noise around 0 for symmetric filters
    if abs(lag) < 0.05:
        return 0.0
    return lag


def compute_autocorrelation_metrics(residuals: np.ndarray) -> tuple[float, float, float]:
    """Compute lag-1 autocorrelation rho1, AR(1) N_eff, and Bartlett integral N_eff."""
    r = np.asarray(residuals, dtype=float)
    n = r.size
    if n < 6:
        return 0.0, float(n), float(n)
    rc = r - float(np.mean(r))
    var = float(np.dot(rc, rc))
    if var <= 1e-18:
        return 0.0, float(n), float(n)

    # Normalized autocorrelation via FFT (fast O(N log N))
    max_lag = min(n // 2, 120)
    ac = np.empty(max_lag + 1, dtype=float)
    ac[0] = 1.0
    for k in range(1, max_lag + 1):
        ac[k] = float(np.dot(rc[:-k], rc[k:]) / var)

    rho1 = float(np.clip(ac[1], -0.999, 0.999))
    if rho1 > 0.0:
        n_eff_ar1 = float(np.clip(n * (1.0 - rho1) / (1.0 + rho1), 1.0, float(n)))
    else:
        n_eff_ar1 = float(n)

    # Bartlett integral autocorrelation time: tau_int = 1 + 2 * sum_{k>=1} (1 - k/n) * ac[k]
    # truncated at first non-positive autocorrelation (standard initial-positive-sequence estimator)
    tau_int = 1.0
    for k in range(1, max_lag + 1):
        if ac[k] <= 0.0:
            break
        tau_int += 2.0 * (1.0 - k / n) * ac[k]
    n_eff = float(np.clip(n / max(1.0, tau_int), 1.0, float(n)))
    return rho1, n_eff_ar1, n_eff


def apply_spiro_smoothing(
    data: SpiroTestData,
    method: SmoothingMethod = "trailing_ma",
    window_s: float = 30.0,
    poly_order: int = 2,
) -> SmoothedSpiroData:
    """Apply time-based smoothing to gases & end-tidal pressures and compute lag & N_eff diagnostics."""
    vo2_s = smooth_time_series(data.time_s, data.vo2_obs, method=method, window_s=window_s, poly_order=poly_order)
    vco2_s = smooth_time_series(data.time_s, data.vco2_obs, method=method, window_s=window_s, poly_order=poly_order)
    ve_s = smooth_time_series(data.time_s, data.ve_obs, method=method, window_s=window_s, poly_order=poly_order)
    peto2_s = smooth_time_series(data.time_s, data.peto2_obs, method=method, window_s=window_s, poly_order=poly_order)
    petco2_s = smooth_time_series(data.time_s, data.petco2_obs, method=method, window_s=window_s, poly_order=poly_order)

    vo2_safe = np.maximum(0.10, vo2_s)
    vco2_safe = np.maximum(0.10, vco2_s)
    rer = vco2_s / vo2_safe
    exco2 = vco2_s * (rer - 1.0)
    ve_vo2 = ve_s / vo2_safe
    ve_vco2 = ve_s / vco2_safe
    fat_g_h = 60.0 * np.maximum(0.0, 1.695 * vo2_s - 1.701 * vco2_s)
    cho_g_h = 60.0 * np.maximum(0.0, 4.210 * vco2_s - 2.962 * vo2_s)

    # Lag & power shift diagnostics
    lag_s = _estimate_phase_lag_s(data.time_s, data.vo2_true, method=method, window_s=window_s, poly_order=poly_order)
    power_shift_w = lag_s * data.protocol.ramp_rate_w_per_s

    # Autocorrelation of smoothed residuals relative to smoothed true signal
    # (isolating the noise/drift correlation structure induced by smoothing + OU drift)
    vo2_true_s = smooth_time_series(data.time_s, data.vo2_true, method=method, window_s=window_s, poly_order=poly_order)
    residuals = vo2_s - vo2_true_s
    rho1, n_eff_ar1, n_eff = compute_autocorrelation_metrics(residuals)
    n_raw = int(data.time_s.size)
    inflation = float(np.sqrt(n_raw / max(1.0, n_eff)))

    label = (
        "Raw (Breath-by-Breath)"
        if method == "raw"
        else f"{SMOOTHING_METHOD_LABELS[method]} ({window_s:.0f} s)"
    )

    diag = SmoothingDiagnostics(
        method=method,
        label=label,
        window_s=0.0 if method == "raw" else float(window_s),
        poly_order=int(poly_order),
        n_raw=n_raw,
        lag_s=lag_s,
        power_shift_w=power_shift_w,
        rho1=rho1,
        n_eff_ar1=n_eff_ar1,
        n_eff=n_eff,
        inflation_factor=inflation,
    )

    return SmoothedSpiroData(
        time_s=data.time_s,
        power_w=data.power_w,
        power_cont_w=data.power_cont_w,
        step_idx=data.step_idx,
        vo2=vo2_s,
        vco2=vco2_s,
        ve=ve_s,
        peto2=peto2_s,
        petco2=petco2_s,
        rer=rer,
        exco2=exco2,
        ve_vo2=ve_vo2,
        ve_vco2=ve_vco2,
        fat_g_h=fat_g_h,
        cho_g_h=cho_g_h,
        diagnostics=diag,
    )
