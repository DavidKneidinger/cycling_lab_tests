"""LT1 (Aerobic / First Lactate Threshold) detection criteria & Monte Carlo stability.

Implements four standard sports-science LT1 criteria and quantifies their
definition disagreement, protocol discretization bias, and test-retest Monte Carlo
instability—especially in the presence of an initial low-intensity lactate dip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.generator import AthleteProfile, NoiseModel, StepProtocol, simulate_step_test

LT1_METHOD_LABELS: dict[str, str] = {
    "baseline_plus_0.5": "Baseline + 0.5 mmol/L",
    "min_plus_0.5": "Minimum + 0.5 mmol/L",
    "fixed_2.0": "Fixed 2.0 mmol/L",
    "first_rise_0.4": "First Step Rise ≥ 0.4 mmol/L",
}

DEFAULT_LT1_METHODS: tuple[str, ...] = (
    "baseline_plus_0.5",
    "min_plus_0.5",
    "fixed_2.0",
    "first_rise_0.4",
)


@dataclass(frozen=True)
class LT1Estimate:
    """Single LT1 estimate from one step test under one criterion."""

    method: str
    label: str
    power: float | None
    lactate: float | None
    threshold_lactate: float | None
    valid: bool
    reason: str = "ok"


@dataclass(frozen=True)
class LT1MethodMCStats:
    """Monte Carlo summary statistics for a single LT1 criterion."""

    method: str
    label: str
    samples: np.ndarray
    n_total: int
    n_valid: int
    n_failed: int
    mean: float
    median: float
    sd: float
    ci_95_low: float
    ci_95_high: float
    width_95: float
    iqr: float
    true_continuous: float | None
    noiseless_discrete: float | None


@dataclass(frozen=True)
class LT1MonteCarloResult:
    """Full Monte Carlo stability output across all selected LT1 criteria."""

    n_sim: int
    seed: int | None
    results: dict[str, LT1MethodMCStats]


def _first_upward_crossing(
    powers: np.ndarray,
    lactates: np.ndarray,
    threshold: float,
    start_idx: int = 0,
) -> float | None:
    """Find first linear-interpolated upward crossing of `threshold` from `start_idx`."""
    if start_idx >= len(powers) - 1:
        return None
    if lactates[start_idx] >= threshold:
        return None
    for i in range(start_idx, len(powers) - 1):
        y0, y1 = float(lactates[i]), float(lactates[i + 1])
        if y0 < threshold - 1e-12 and y1 >= threshold - 1e-12 and y1 > y0:
            frac = np.clip((threshold - y0) / (y1 - y0), 0.0, 1.0)
            return float(powers[i] + frac * (powers[i + 1] - powers[i]))
    return None


def detect_lt1(
    powers: np.ndarray,
    lactates: np.ndarray,
    method: str,
    delta: float = 0.5,
    fixed_level: float = 2.0,
    step_rise: float = 0.4,
) -> LT1Estimate:
    """Apply a single LT1 criterion to observed (power, lactate) stage data."""
    p = np.asarray(powers, dtype=float)
    y = np.asarray(lactates, dtype=float)
    if len(p) != len(y) or len(p) < 2:
        raise ValueError("powers and lactates must have equal length >= 2.")

    # Ensure monotonic ordering by measured power
    order = np.argsort(p)
    p = p[order]
    y = y[order]

    label = LT1_METHOD_LABELS.get(method, method)

    if method == "baseline_plus_0.5":
        thresh = float(y[0] + delta)
        p_star = _first_upward_crossing(p, y, thresh, start_idx=0)
        if p_star is None:
            return LT1Estimate(method, label, None, None, thresh, False, "threshold_not_reached")
        return LT1Estimate(method, label, p_star, thresh, thresh, True, "ok")

    if method == "min_plus_0.5":
        idx_min = int(np.argmin(y))
        thresh = float(y[idx_min] + delta)
        p_star = _first_upward_crossing(p, y, thresh, start_idx=idx_min)
        if p_star is None:
            return LT1Estimate(method, label, None, None, thresh, False, "threshold_not_reached")
        return LT1Estimate(method, label, p_star, thresh, thresh, True, "ok")

    if method == "fixed_2.0":
        idx_min = int(np.argmin(y))
        thresh = float(fixed_level)
        p_star = _first_upward_crossing(p, y, thresh, start_idx=idx_min)
        if p_star is None:
            reason = "always_above_threshold" if y[idx_min] >= thresh else "threshold_not_reached"
            return LT1Estimate(method, label, None, None, thresh, False, reason)
        return LT1Estimate(method, label, p_star, thresh, thresh, True, "ok")

    if method == "first_rise_0.4":
        idx_min = int(np.argmin(y))
        diffs = np.diff(y)
        for i in range(idx_min, len(diffs)):
            if diffs[i] >= step_rise - 1e-12:
                return LT1Estimate(
                    method=method,
                    label=label,
                    power=float(p[i]),
                    lactate=float(y[i]),
                    threshold_lactate=float(y[i] + step_rise),
                    valid=True,
                    reason="ok",
                )
        return LT1Estimate(method, label, None, None, None, False, "no_step_rise_reached")

    raise ValueError(f"Unknown LT1 method: {method!r}. Expected one of {DEFAULT_LT1_METHODS}.")


def detect_all_lt1(
    powers: np.ndarray,
    lactates: np.ndarray,
    methods: tuple[str, ...] | list[str] = DEFAULT_LT1_METHODS,
    delta: float = 0.5,
    fixed_level: float = 2.0,
    step_rise: float = 0.4,
) -> dict[str, LT1Estimate]:
    """Evaluate all requested LT1 criteria on one step test."""
    return {
        m: detect_lt1(
            powers=powers,
            lactates=lactates,
            method=m,
            delta=delta,
            fixed_level=fixed_level,
            step_rise=step_rise,
        )
        for m in methods
    }


def true_lt1_references(
    athlete: AthleteProfile,
    protocol: StepProtocol,
    methods: tuple[str, ...] | list[str] = DEFAULT_LT1_METHODS,
    delta: float = 0.5,
    fixed_level: float = 2.0,
    step_rise: float = 0.4,
) -> dict[str, dict[str, float | None]]:
    """Compute noiseless ground-truth LT1 values (continuous curve & discrete stages)."""
    p_min, p_max = protocol.min_power, protocol.max_power
    powers = protocol.powers
    lac_true = np.asarray(athlete.true_lactate(powers), dtype=float)

    discrete_ests = detect_all_lt1(
        powers,
        lac_true,
        methods=methods,
        delta=delta,
        fixed_level=fixed_level,
        step_rise=step_rise,
    )

    _, lac_curve_min = athlete.true_minimum(p_min=p_min, p_max=p_max)
    lac_start = float(athlete.true_lactate(p_min))

    refs: dict[str, dict[str, float | None]] = {}
    for m in methods:
        if m == "baseline_plus_0.5":
            cont = athlete.true_power_at_lactate(lac_start + delta, p_min=p_min, p_max=p_max)
        elif m == "min_plus_0.5":
            cont = athlete.true_power_at_lactate(lac_curve_min + delta, p_min=p_min, p_max=p_max)
        elif m == "fixed_2.0":
            cont = athlete.true_power_at_lactate(fixed_level, p_min=p_min, p_max=p_max)
        elif m == "first_rise_0.4":
            # Discrete step-jump heuristic has no step-independent continuous analogue;
            # use the noiseless discrete protocol value as its protocol-defined reference.
            cont = discrete_ests[m].power
        else:
            cont = None

        refs[m] = {
            "true_continuous": cont,
            "noiseless_discrete": discrete_ests[m].power,
        }
    return refs


def run_lt1_monte_carlo(
    athlete: AthleteProfile,
    protocol: StepProtocol,
    noise: NoiseModel,
    n_sim: int = 1000,
    seed: int | None = 42,
    methods: tuple[str, ...] | list[str] = DEFAULT_LT1_METHODS,
    delta: float = 0.5,
    fixed_level: float = 2.0,
    step_rise: float = 0.4,
) -> LT1MonteCarloResult:
    """Run Monte Carlo simulation quantifying LT1 instability across criteria."""
    if n_sim < 1:
        raise ValueError("n_sim must be >= 1.")

    rng = np.random.default_rng(seed)
    refs = true_lt1_references(
        athlete,
        protocol,
        methods=methods,
        delta=delta,
        fixed_level=fixed_level,
        step_rise=step_rise,
    )

    raw_samples: dict[str, list[float]] = {m: [] for m in methods}
    failed_counts: dict[str, int] = {m: 0 for m in methods}

    for _ in range(n_sim):
        sim = simulate_step_test(athlete, protocol, noise, rng=rng)
        ests = detect_all_lt1(
            sim.power_obs,
            sim.lac_obs,
            methods=methods,
            delta=delta,
            fixed_level=fixed_level,
            step_rise=step_rise,
        )
        for m, est in ests.items():
            if est.valid and est.power is not None and np.isfinite(est.power):
                raw_samples[m].append(est.power)
            else:
                failed_counts[m] += 1

    results: dict[str, LT1MethodMCStats] = {}
    for m in methods:
        arr = np.asarray(raw_samples[m], dtype=float)
        n_valid = int(len(arr))
        n_failed = int(failed_counts[m])
        if n_valid > 0:
            mean = float(np.mean(arr))
            median = float(np.median(arr))
            sd = float(np.std(arr, ddof=1)) if n_valid > 1 else 0.0
            ci_low, ci_high = (float(x) for x in np.percentile(arr, [2.5, 97.5]))
            q25, q75 = (float(x) for x in np.percentile(arr, [25.0, 75.0]))
            width_95 = ci_high - ci_low
            iqr = q75 - q25
        else:
            mean = median = sd = ci_low = ci_high = width_95 = iqr = float("nan")

        results[m] = LT1MethodMCStats(
            method=m,
            label=LT1_METHOD_LABELS.get(m, m),
            samples=arr,
            n_total=n_sim,
            n_valid=n_valid,
            n_failed=n_failed,
            mean=mean,
            median=median,
            sd=sd,
            ci_95_low=ci_low,
            ci_95_high=ci_high,
            width_95=width_95,
            iqr=iqr,
            true_continuous=refs[m]["true_continuous"],
            noiseless_discrete=refs[m]["noiseless_discrete"],
        )

    return LT1MonteCarloResult(n_sim=n_sim, seed=seed, results=results)
