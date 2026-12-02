"""Module 2: Pure Cycling Step-Test Spiroergometry Generator & Calibrated Erratic Noise Engine.

Simulates a pure graded cycling step test with a 60 s resting baseline (0 W) producing
breath-by-breath time series that mirror real Cortex MetaMax / MetaSoft CPET reports:
    - VE     (L/min): Minute ventilation (linear below VT2, steep hyperventilation above VT2)
    - VO2    (L/min): Oxygen uptake (Phase II kinetics + high-intensity slow component)
    - VCO2   (L/min): Carbon dioxide output (V-Slope buffering at VT1 + CO2 blow-off above VT2)
    - PetO2  (mmHg) : End-tidal O2 partial pressure (alveolar gas equation)
    - PetCO2 (mmHg) : End-tidal CO2 partial pressure (isocapnic plateau -> drop above VT2)

Underlying physiology uses smooth softplus transitions parameterized by Transition Sharpness
kappa in [0, 1] and multi-channel first-order kinetics (tau_O2 ~ 35 s, tau_CO2 ~ 45 s,
tau_VE ~ 50 s) so step transitions look organic rather than robotic square staircases.

Real-world CPET disturbances separate shared ventilatory jitter from smaller independent
gas-analyzer noise, with soft-clipped Ornstein-Uhlenbeck drift + sighs and light mask leaks
so signals never collapse unphysically at exhaustion and Fat oxidation stays cleanly at 0 g/h
above VT2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def _softplus(z: np.ndarray | float, smoothness: float) -> np.ndarray | float:
    """Numerically stable softplus_s(z) = s * ln(1 + exp(z / s))."""
    s = max(float(smoothness), 1e-6)
    u = np.asarray(z, dtype=float) / s
    val = s * np.where(u > 30.0, u, np.log1p(np.exp(np.clip(u, -60.0, 30.0))))
    if np.ndim(z) == 0:
        return float(val)
    return val


def _soft_clip(x: np.ndarray, limit: float) -> np.ndarray:
    """Smoothly saturate an array within (-limit, +limit) using tanh."""
    lim = max(float(limit), 1e-6)
    return lim * np.tanh(np.asarray(x, dtype=float) / lim)


def sharpness_to_smoothness(sharpness: float) -> float:
    """Map Transition Sharpness kappa in [0, 1] inversely to softplus width s in [0.02, 0.45] L/min."""
    k = float(np.clip(sharpness, 0.0, 1.0))
    s_max, s_min = 0.45, 0.02
    return float(s_max * ((s_min / s_max) ** k))


def compute_dead_space_fraction(ve: np.ndarray | float) -> np.ndarray | float:
    """Physiological dead-space fraction VD/VT dropping smoothly from ~0.34 at rest to ~0.18 in exercise."""
    ve_arr = np.asarray(ve, dtype=float)
    vd_vt = 0.18 + 0.16 * np.exp(-np.maximum(0.0, ve_arr - 22.0) / 35.0)
    vd_vt = np.clip(vd_vt, 0.16, 0.38)
    if np.ndim(ve) == 0:
        return float(vd_vt)
    return vd_vt


def compute_end_tidal_pressures(
    vo2: np.ndarray | float,
    vco2: np.ndarray | float,
    ve: np.ndarray | float,
    pio2_mmhg: float = 143.0,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Compute coupled (PetO2, PetCO2) in mmHg via the alveolar gas equation.

    Uses physiological dead-space fraction VD/VT (0.34 at rest -> 0.18 in exercise):
        VA     = VE * (1 - VD/VT)
        PetCO2 = 863 * VCO2 / VA
        PetO2  = PIO2 - 863 * VO2 / VA
    """
    vo2_arr = np.asarray(vo2, dtype=float)
    vco2_arr = np.asarray(vco2, dtype=float)
    ve_arr = np.asarray(ve, dtype=float)

    vd_vt = np.asarray(compute_dead_space_fraction(ve_arr), dtype=float)
    va = np.maximum(1.5, ve_arr * (1.0 - vd_vt))

    petco2 = np.clip(863.0 * vco2_arr / va, 15.0, 62.0)
    peto2 = np.clip(float(pio2_mmhg) - 863.0 * vo2_arr / va, 68.0, 138.0)

    if np.ndim(vo2) == 0 and np.ndim(vco2) == 0 and np.ndim(ve) == 0:
        return float(peto2), float(petco2)
    return peto2, petco2


@dataclass(frozen=True)
class SpiroStepProtocol:
    """Pure graded cycling step-test protocol with optional 60 s resting baseline."""

    start_power_w: float = 110.0
    step_increment_w: float = 30.0
    step_duration_s: float = 180.0
    max_power_w: float = 440.0
    rest_baseline_s: float = 60.0

    def __post_init__(self) -> None:
        if self.start_power_w <= 0:
            raise ValueError("start_power_w must be positive.")
        if self.step_increment_w <= 0:
            raise ValueError("step_increment_w must be positive.")
        if self.step_duration_s < 30.0:
            raise ValueError("step_duration_s must be >= 30 s.")
        if self.max_power_w <= self.start_power_w + 2 * self.step_increment_w:
            raise ValueError("max_power_w must allow at least 4 steps.")
        if self.rest_baseline_s < 0:
            raise ValueError("rest_baseline_s must be non-negative.")

    @property
    def step_powers(self) -> np.ndarray:
        n_steps = int(np.floor((self.max_power_w - self.start_power_w) / self.step_increment_w + 1e-9)) + 1
        return self.start_power_w + np.arange(n_steps, dtype=float) * self.step_increment_w

    @property
    def n_steps(self) -> int:
        return int(self.step_powers.size)

    @property
    def total_duration_s(self) -> float:
        return float(self.rest_baseline_s + self.n_steps * self.step_duration_s)

    @property
    def ramp_rate_w_per_s(self) -> float:
        """Equivalent average power increase rate (W/s) across steps."""
        return float(self.step_increment_w / self.step_duration_s)

    def power_at_time(self, t: np.ndarray | float) -> np.ndarray | float:
        """Exact piecewise-constant ergometer step power (W) at time t (s)."""
        tv = np.asarray(t, dtype=float)
        powers = self.step_powers
        out = np.zeros_like(tv, dtype=float)
        active = tv >= self.rest_baseline_s
        if np.any(active):
            idx = np.floor((tv[active] - self.rest_baseline_s) / self.step_duration_s).astype(int)
            idx = np.clip(idx, 0, len(powers) - 1)
            out[active] = powers[idx]
        if np.ndim(t) == 0:
            return float(out)
        return out

    def continuous_power_at_time(self, t: np.ndarray | float) -> np.ndarray | float:
        """Smooth linear reference workload passing through each step's midpoint."""
        tv = np.asarray(t, dtype=float)
        p_cont = self.start_power_w + (
            (tv - self.rest_baseline_s - 0.5 * self.step_duration_s) / self.step_duration_s
        ) * self.step_increment_w
        p_cont = np.where(
            tv < self.rest_baseline_s,
            0.0,
            np.clip(
                p_cont,
                self.start_power_w - 0.5 * self.step_increment_w,
                float(self.step_powers[-1]) + 0.5 * self.step_increment_w,
            ),
        )
        if np.ndim(t) == 0:
            return float(p_cont)
        return p_cont

    def step_index_at_time(self, t: np.ndarray) -> np.ndarray:
        """Return 0-based step index (-1 during resting baseline)."""
        tv = np.asarray(t, dtype=float)
        idx = np.full(tv.shape, -1, dtype=int)
        active = tv >= self.rest_baseline_s
        if np.any(active):
            raw = np.floor((tv[active] - self.rest_baseline_s) / self.step_duration_s).astype(int)
            idx[active] = np.clip(raw, 0, self.n_steps - 1)
        return idx


@dataclass(frozen=True)
class SpiroAthleteProfile:
    """Clean underlying 3-gas + end-tidal physiological model with known true thresholds."""

    vt1_true_w: float = 240.0
    vt2_true_w: float = 330.0
    baseline_rer: float = 0.86
    sharpness: float = 0.35
    tau_kin_s: float = 35.0
    tau_co2_s: float | None = None
    tau_ve_s: float | None = None
    vo2_rest: float = 0.62
    vco2_rest: float = 0.55
    vo2_intercept: float = 0.70
    vo2_slope: float = 0.0096
    vo2_ceiling_knee: float = 4.55
    ve_intercept: float = 9.5
    ve_slope_base: float = 23.5
    ve_slope_excess: float = 36.0
    vco2_blowoff_excess: float = 0.55
    pio2_mmhg: float = 143.0

    def __post_init__(self) -> None:
        if self.vt2_true_w <= self.vt1_true_w + 20.0:
            raise ValueError("vt2_true_w must exceed vt1_true_w by at least 20 W.")
        if not (0.72 <= self.baseline_rer <= 0.98):
            raise ValueError("baseline_rer must lie in [0.72, 0.98].")
        if not (0.0 <= self.sharpness <= 1.0):
            raise ValueError("sharpness must lie in [0.0, 1.0].")
        if self.tau_kin_s < 0.0:
            raise ValueError("tau_kin_s must be non-negative.")

    @property
    def tau_o2_eff(self) -> float:
        return float(self.tau_kin_s)

    @property
    def tau_co2_eff(self) -> float:
        if self.tau_co2_s is not None:
            return float(self.tau_co2_s)
        return float(self.tau_kin_s * (45.0 / 35.0))

    @property
    def tau_ve_eff(self) -> float:
        if self.tau_ve_s is not None:
            return float(self.tau_ve_s)
        return float(self.tau_kin_s * (50.0 / 35.0))

    @property
    def smoothness(self) -> float:
        return sharpness_to_smoothness(self.sharpness)

    def _vo2_exercise_base(self, power_w: np.ndarray | float) -> np.ndarray | float:
        """Exercise steady-state VO2 (L/min) with gentle upper aerobic ceiling."""
        p = np.asarray(power_w, dtype=float)
        vo2_lin = self.vo2_intercept + self.vo2_slope * p
        # Gentle physiological ceiling near VO2peak (~4.75-4.95 L/min at 440 W)
        val = vo2_lin - 0.30 * np.asarray(_softplus(vo2_lin - self.vo2_ceiling_knee, 0.35), dtype=float)
        if np.ndim(power_w) == 0:
            return float(val)
        return val

    def vo2_ss(self, power_w: np.ndarray | float) -> np.ndarray | float:
        """Steady-state VO2 (L/min) at given cycling power (0 W returns resting VO2)."""
        p = np.asarray(power_w, dtype=float)
        ex = np.asarray(self._vo2_exercise_base(p), dtype=float)
        val = np.where(p <= 1e-6, self.vo2_rest, ex)
        if np.ndim(power_w) == 0:
            return float(val)
        return val

    def _vco2_params(self) -> tuple[float, float, float, float, float, float]:
        """Return (v1, v2, m1, b_c, delta_m1, delta_m2) calibrated to baseline_rer, VT1, and VT2."""
        v_ref = float(self.vo2_ss(110.0))
        v1 = float(self.vo2_ss(self.vt1_true_w))
        v2 = float(self.vo2_ss(self.vt2_true_w))
        s = self.smoothness

        # Aerobic V-Slope S1 ~ 0.90 at default baseline_rer = 0.86
        m1 = float(np.clip(self.baseline_rer + 0.04, 0.84, 0.965))
        delta_m2 = float(self.vco2_blowoff_excess)

        sp1_ref = float(_softplus(v_ref - v1, s))
        sp1_v2 = float(_softplus(v2 - v1, s))
        sp2_ref = float(_softplus(v_ref - v2, s))
        sp2_v2 = float(_softplus(v2 - v2, s))

        # Calibrate VT1 buffering slope so RER crosses ~1.00 right around VT2
        vco2_base_v2 = self.baseline_rer * v_ref + m1 * (v2 - v_ref) + delta_m2 * (sp2_v2 - sp2_ref)
        denom = max(0.20, sp1_v2 - sp1_ref)
        delta_m1 = float(np.clip((1.00 * v2 - vco2_base_v2) / denom, 0.28, 0.72))
        b_c = self.baseline_rer * v_ref - m1 * v_ref - delta_m1 * sp1_ref - delta_m2 * sp2_ref
        return v1, v2, m1, b_c, delta_m1, delta_m2

    def vco2_from_vo2(self, vo2: np.ndarray | float) -> np.ndarray | float:
        """Clean exercise VCO2 (L/min) from VO2 (L/min) with VT1 buffering + VT2 blow-off."""
        v = np.asarray(vo2, dtype=float)
        v1, v2, m1, b_c, delta_m1, delta_m2 = self._vco2_params()
        val = (
            b_c
            + m1 * v
            + delta_m1 * np.asarray(_softplus(v - v1, self.smoothness), dtype=float)
            + delta_m2 * np.asarray(_softplus(v - v2, self.smoothness), dtype=float)
        )
        # Smoothly blend down to resting VCO2 below low exercise VO2
        val = np.maximum(0.20, val)
        if np.ndim(vo2) == 0:
            return float(val)
        return val

    def vco2_ss(self, power_w: np.ndarray | float) -> np.ndarray | float:
        """Steady-state VCO2 (L/min) at given cycling power (0 W returns resting VCO2)."""
        p = np.asarray(power_w, dtype=float)
        ex = np.asarray(self.vco2_from_vo2(self._vo2_exercise_base(p)), dtype=float)
        val = np.where(p <= 1e-6, self.vco2_rest, ex)
        if np.ndim(power_w) == 0:
            return float(val)
        return val

    def ve_from_vco2(self, vco2: np.ndarray | float) -> np.ndarray | float:
        """Clean VE (L/min) from VCO2 (L/min) with steep respiratory compensation above VT2."""
        vc = np.asarray(vco2, dtype=float)
        vco2_vt2 = float(self.vco2_ss(self.vt2_true_w))
        val = (
            self.ve_intercept
            + self.ve_slope_base * vc
            + self.ve_slope_excess * np.asarray(_softplus(vc - vco2_vt2, self.smoothness), dtype=float)
        )
        val = np.maximum(8.0, val)
        if np.ndim(vco2) == 0:
            return float(val)
        return val

    def ve_ss(self, power_w: np.ndarray | float) -> np.ndarray | float:
        """Steady-state VE (L/min) at given cycling power."""
        return self.ve_from_vco2(self.vco2_ss(power_w))

    def pet_ss(self, power_w: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Steady-state (PetO2, PetCO2) in mmHg at given cycling power."""
        return compute_end_tidal_pressures(
            self.vo2_ss(power_w),
            self.vco2_ss(power_w),
            self.ve_ss(power_w),
            pio2_mmhg=self.pio2_mmhg,
        )

    def fat_ss(self, power_w: np.ndarray | float) -> np.ndarray | float:
        """Clean steady-state fat oxidation (g/h) using Jeukendrup & Wallis (2005)."""
        vo2 = np.asarray(self.vo2_ss(power_w), dtype=float)
        vco2 = np.asarray(self.vco2_ss(power_w), dtype=float)
        fat = 60.0 * np.maximum(0.0, 1.695 * vo2 - 1.701 * vco2)
        if np.ndim(power_w) == 0:
            return float(fat)
        return fat

    def cho_ss(self, power_w: np.ndarray | float) -> np.ndarray | float:
        """Clean steady-state carbohydrate oxidation (g/h) using Jeukendrup & Wallis (2005)."""
        vo2 = np.asarray(self.vo2_ss(power_w), dtype=float)
        vco2 = np.asarray(self.vco2_ss(power_w), dtype=float)
        cho = 60.0 * np.maximum(0.0, 4.210 * vco2 - 2.962 * vo2)
        if np.ndim(power_w) == 0:
            return float(cho)
        return cho

    def fatmax_true(self, p_min: float = 80.0, p_max: float = 440.0) -> tuple[float, float]:
        """Return (fatmax_true_w, peak_fat_g_h) of the clean steady-state fat curve."""
        grid = np.linspace(p_min, p_max, 500)
        fats = np.asarray(self.fat_ss(grid), dtype=float)
        idx = int(np.argmax(fats))
        if fats[idx] <= 0.0:
            return float(p_min), 0.0
        lo = float(grid[max(0, idx - 2)])
        hi = float(grid[min(len(grid) - 1, idx + 2)])
        res = minimize_scalar(lambda p: -float(self.fat_ss(p)), bounds=(lo, hi), method="bounded")
        p_best = float(res.x)
        return p_best, float(self.fat_ss(p_best))


@dataclass(frozen=True)
class SpiroNoiseModel:
    """Calibrated real-world non-periodic CPET disturbance and sensor-error model."""

    sigma_bbb_shared: float = 0.06
    sigma_bbb_gas: float = 0.025
    drift_amp: float = 0.03
    drift_gas_amp: float = 0.01
    leak_rate_per_min: float = 0.08
    co2_bias_pct: float = 0.0
    channel_lag_s: float = 0.0
    sigma_pet_mmhg: float = 0.8

    def __post_init__(self) -> None:
        if self.sigma_bbb_shared < 0 or self.sigma_bbb_gas < 0:
            raise ValueError("Breath-by-breath noise amplitudes must be non-negative.")
        if self.drift_amp < 0 or self.drift_gas_amp < 0:
            raise ValueError("Drift amplitudes must be non-negative.")
        if self.leak_rate_per_min < 0:
            raise ValueError("leak_rate_per_min must be non-negative.")
        if self.channel_lag_s < 0:
            raise ValueError("channel_lag_s must be non-negative.")
        if self.sigma_pet_mmhg < 0:
            raise ValueError("sigma_pet_mmhg must be non-negative.")


SPIRO_NOISE_PRESETS: dict[str, SpiroNoiseModel] = {
    "Clean (No Disturbances)": SpiroNoiseModel(
        sigma_bbb_shared=0.0,
        sigma_bbb_gas=0.0,
        drift_amp=0.0,
        drift_gas_amp=0.0,
        leak_rate_per_min=0.0,
        co2_bias_pct=0.0,
        channel_lag_s=0.0,
        sigma_pet_mmhg=0.0,
    ),
    "Typical Lab CPET (Erratic Drift + Light Leaks)": SpiroNoiseModel(
        sigma_bbb_shared=0.06,
        sigma_bbb_gas=0.025,
        drift_amp=0.03,
        drift_gas_amp=0.01,
        leak_rate_per_min=0.08,
        co2_bias_pct=0.0,
        channel_lag_s=0.0,
        sigma_pet_mmhg=0.8,
    ),
    "Noisy Field / Loose Mask + 2% CO2 Bias": SpiroNoiseModel(
        sigma_bbb_shared=0.085,
        sigma_bbb_gas=0.035,
        drift_amp=0.05,
        drift_gas_amp=0.018,
        leak_rate_per_min=0.18,
        co2_bias_pct=2.0,
        channel_lag_s=1.5,
        sigma_pet_mmhg=1.1,
    ),
}


@dataclass(frozen=True)
class SpiroTestData:
    """Complete breath-by-breath dataset from one simulated pure cycling step test."""

    time_s: np.ndarray
    power_w: np.ndarray
    power_cont_w: np.ndarray
    step_idx: np.ndarray
    # Clean underlying physiology
    vo2_true: np.ndarray
    vco2_true: np.ndarray
    ve_true: np.ndarray
    peto2_true: np.ndarray
    petco2_true: np.ndarray
    # Observed (corrupted) breath-by-breath measurements
    vo2_obs: np.ndarray
    vco2_obs: np.ndarray
    ve_obs: np.ndarray
    peto2_obs: np.ndarray
    petco2_obs: np.ndarray
    # Diagnostic disturbance traces
    drift_trace: np.ndarray
    leak_mask: np.ndarray
    # Metadata
    protocol: SpiroStepProtocol
    athlete: SpiroAthleteProfile
    noise: SpiroNoiseModel
    fatmax_true_w: float
    fatmax_true_g_h: float
    seed: int | None = None

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "time_s": self.time_s,
                "step_idx": self.step_idx,
                "power_w": self.power_w,
                "vo2_true": self.vo2_true,
                "vco2_true": self.vco2_true,
                "ve_true": self.ve_true,
                "peto2_true": self.peto2_true,
                "petco2_true": self.petco2_true,
                "vo2_obs": self.vo2_obs,
                "vco2_obs": self.vco2_obs,
                "ve_obs": self.ve_obs,
                "peto2_obs": self.peto2_obs,
                "petco2_obs": self.petco2_obs,
            }
        )


def _generate_breath_timestamps(
    protocol: SpiroStepProtocol,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate irregular breath timestamps with breathing rate rising from ~22 to ~62 bpm."""
    t_total = protocol.total_duration_s
    p_min = protocol.start_power_w
    p_max = float(protocol.step_powers[-1])
    p_span = max(1.0, p_max - p_min)

    times: list[float] = []
    t = 0.0
    while t < t_total:
        p = float(protocol.power_at_time(t))
        if p <= 0.0:
            bf_bpm = 22.0
        else:
            frac = float(np.clip((p - p_min) / p_span, 0.0, 1.0))
            bf_bpm = 24.0 + 38.0 * (frac ** 1.25)
        dt_mean = 60.0 / bf_bpm
        dt = dt_mean * float(rng.uniform(0.90, 1.10))
        t += dt
        if t <= t_total:
            times.append(t)
    return np.asarray(times, dtype=float)


def _integrate_first_order_step_series(
    time_s: np.ndarray,
    protocol: SpiroStepProtocol,
    target_for_power,
    tau_s: float,
    y_init: float,
    slow_comp_amp_fn=None,
    tau_slow_s: float = 160.0,
) -> np.ndarray:
    """Exact vectorized first-order exponential integration across piecewise-constant steps."""
    powers = np.asarray(protocol.power_at_time(time_s), dtype=float)
    if tau_s <= 1e-6 or time_s.size == 0:
        return np.asarray(target_for_power(powers), dtype=float)

    # Build contiguous piecewise-constant segments: (t_start, t_end, power)
    segments: list[tuple[float, float, float]] = []
    if protocol.rest_baseline_s > 0.0:
        segments.append((0.0, float(protocol.rest_baseline_s), 0.0))
    for j, p_val in enumerate(protocol.step_powers):
        t0 = float(protocol.rest_baseline_s + j * protocol.step_duration_s)
        t1 = float(t0 + protocol.step_duration_s)
        segments.append((t0, t1, float(p_val)))

    # Precompute steady-state target once per segment (13 values instead of 1500 calls)
    seg_powers = np.asarray([s[2] for s in segments], dtype=float)
    seg_y_ss = np.asarray(target_for_power(seg_powers), dtype=float)
    seg_sc_ss = (
        np.asarray([float(slow_comp_amp_fn(p)) for p in seg_powers], dtype=float)
        if slow_comp_amp_fn is not None
        else np.zeros(len(segments), dtype=float)
    )

    out = np.empty_like(time_s, dtype=float)
    y_fast = float(y_init)
    y_slow = 0.0
    n_seg = len(segments)
    for k, (t0, t1, _) in enumerate(segments):
        y_ss = float(seg_y_ss[k])
        sc_ss = float(seg_sc_ss[k])
        if k < n_seg - 1:
            mask = (time_s >= t0) & (time_s < t1)
        else:
            mask = time_s >= t0
        if np.any(mask):
            dt = time_s[mask] - t0
            fast_vals = y_ss + (y_fast - y_ss) * np.exp(-dt / tau_s)
            if slow_comp_amp_fn is not None:
                slow_vals = sc_ss + (y_slow - sc_ss) * np.exp(-dt / tau_slow_s)
                out[mask] = fast_vals + slow_vals
            else:
                out[mask] = fast_vals
        # Exact state at the end of segment [t0, t1]
        dur = t1 - t0
        y_fast = y_ss + (y_fast - y_ss) * float(np.exp(-dur / tau_s))
        if slow_comp_amp_fn is not None:
            y_slow = sc_ss + (y_slow - sc_ss) * float(np.exp(-dur / tau_slow_s))

    return out


def _simulate_clean_kinetics(
    time_s: np.ndarray,
    protocol: SpiroStepProtocol,
    athlete: SpiroAthleteProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate organic multi-channel VO2, VCO2, and VE curves with slow component."""
    has_rest = protocol.rest_baseline_s > 0.0
    p_init = 0.0 if has_rest else 0.5 * protocol.start_power_w

    # High-intensity VO2 slow component above VT1 (strengthening above VT2, softly capped)
    def _vo2_slow_amp(p: float) -> float:
        if p <= 0.0:
            return 0.0
        above1 = float(_softplus(p - athlete.vt1_true_w, 25.0))
        above2 = float(_softplus(p - athlete.vt2_true_w, 20.0))
        raw_sc = 0.0007 * above1 + 0.0008 * above2
        return float(min(0.18, raw_sc))

    vo2_raw = _integrate_first_order_step_series(
        time_s=time_s,
        protocol=protocol,
        target_for_power=athlete.vo2_ss,
        tau_s=athlete.tau_o2_eff,
        y_init=float(athlete.vo2_ss(p_init)),
        slow_comp_amp_fn=_vo2_slow_amp if athlete.tau_o2_eff > 1e-6 else None,
        tau_slow_s=175.0,
    )
    # Enforce realistic aerobic ceiling (< 4.90 L/min)
    vo2_true = np.minimum(4.90, vo2_raw)

    # VCO2 slow component mirrors metabolic + buffering drift above VT1
    def _vco2_slow_amp(p: float) -> float:
        if p <= 0.0:
            return 0.0
        above1 = float(_softplus(p - athlete.vt1_true_w, 25.0))
        above2 = float(_softplus(p - athlete.vt2_true_w, 20.0))
        return float(min(0.24, 0.0010 * above1 + 0.0012 * above2))

    vco2_true = _integrate_first_order_step_series(
        time_s=time_s,
        protocol=protocol,
        target_for_power=athlete.vco2_ss,
        tau_s=athlete.tau_co2_eff,
        y_init=float(athlete.vco2_ss(p_init)),
        slow_comp_amp_fn=_vco2_slow_amp if athlete.tau_co2_eff > 1e-6 else None,
        tau_slow_s=175.0,
    )

    # VE slow component captures progressive hyperventilation drift above VT2
    def _ve_slow_amp(p: float) -> float:
        if p <= 0.0:
            return 0.0
        above2 = float(_softplus(p - athlete.vt2_true_w, 20.0))
        return float(min(6.0, 0.05 * above2))

    ve_true = _integrate_first_order_step_series(
        time_s=time_s,
        protocol=protocol,
        target_for_power=athlete.ve_ss,
        tau_s=athlete.tau_ve_eff,
        y_init=float(athlete.ve_ss(p_init)),
        slow_comp_amp_fn=_ve_slow_amp if athlete.tau_ve_eff > 1e-6 else None,
        tau_slow_s=150.0,
    )
    return vo2_true, vco2_true, ve_true


def _simulate_ou_process(
    time_s: np.ndarray,
    amp: float,
    tau_fast_range: tuple[float, float],
    tau_slow_range: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Two-timescale non-periodic Ornstein-Uhlenbeck process with unit-variance combination."""
    n = time_s.size
    if amp <= 0.0 or n == 0:
        return np.zeros(n, dtype=float)

    tau_fast = float(rng.uniform(*tau_fast_range))
    tau_slow = float(rng.uniform(*tau_slow_range))

    ou_fast = np.zeros(n, dtype=float)
    ou_slow = np.zeros(n, dtype=float)
    ou_fast[0] = rng.normal(0.0, 1.0)
    ou_slow[0] = rng.normal(0.0, 1.0)
    dts = np.diff(time_s)
    phi_f = np.exp(-dts / tau_fast)
    phi_s = np.exp(-dts / tau_slow)
    std_f = np.sqrt(np.maximum(0.0, 1.0 - phi_f ** 2))
    std_s = np.sqrt(np.maximum(0.0, 1.0 - phi_s ** 2))
    eps_f = rng.normal(0.0, 1.0, size=n - 1)
    eps_s = rng.normal(0.0, 1.0, size=n - 1)
    for i in range(n - 1):
        ou_fast[i + 1] = phi_f[i] * ou_fast[i] + std_f[i] * eps_f[i]
        ou_slow[i + 1] = phi_s[i] * ou_slow[i] + std_s[i] * eps_s[i]

    return amp * (0.65 * ou_slow + 0.76 * ou_fast)


def _simulate_ou_drift_and_sighs(
    time_s: np.ndarray,
    drift_amp: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate bounded non-periodic OU ventilatory drift + occasional brief sighs."""
    n = time_s.size
    if drift_amp <= 0.0 or n == 0:
        return np.zeros(n, dtype=float)

    drift = _simulate_ou_process(time_s, drift_amp, (28.0, 52.0), (65.0, 125.0), rng)

    # Occasional brief irregular sighs / breathing bursts (duration 6-18 s, bounded amplitude)
    t_span = float(time_s[-1] - time_s[0])
    expected_sighs = max(0.0, t_span / 180.0)
    n_sighs = int(rng.poisson(expected_sighs))
    for _ in range(n_sighs):
        t0 = float(rng.uniform(time_s[0] + 20.0, max(time_s[0] + 25.0, time_s[-1] - 20.0)))
        dur = float(rng.uniform(6.0, 18.0))
        sign = 1.0 if rng.random() < 0.80 else -1.0
        amp = sign * drift_amp * float(rng.uniform(1.2, 2.0))
        sigma_t = dur / 3.0
        drift += amp * np.exp(-0.5 * ((time_s - t0) / sigma_t) ** 2)

    # Soft-clip OU drift so extreme excursions never collapse signals unphysically
    cap = min(0.14, max(0.06, 2.8 * drift_amp))
    return _soft_clip(drift, cap)


def _simulate_mask_leaks(
    time_s: np.ndarray,
    leak_rate_per_min: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate intermittent asymmetric mask leakage dilution multipliers (bounded)."""
    n = time_s.size
    m_ve = np.ones(n, dtype=float)
    m_vo2 = np.ones(n, dtype=float)
    m_vco2 = np.ones(n, dtype=float)
    leak_mask = np.zeros(n, dtype=bool)
    if leak_rate_per_min <= 0.0 or n == 0:
        return m_ve, m_vo2, m_vco2, leak_mask

    dur_min = float(time_s[-1] - time_s[0]) / 60.0
    n_leaks = int(rng.poisson(max(0.0, leak_rate_per_min * dur_min)))
    for _ in range(n_leaks):
        t_start = float(rng.uniform(time_s[0] + 15.0, max(time_s[0] + 25.0, time_s[-1] - 25.0)))
        dur = float(rng.uniform(10.0, 32.0))
        t_end = t_start + dur
        drop_base = float(rng.uniform(0.04, 0.10))
        drop_ve = drop_base * float(rng.uniform(0.95, 1.10))
        drop_vo2 = drop_base * float(rng.uniform(0.85, 1.05))
        drop_vco2 = drop_base * float(rng.uniform(0.80, 1.02))

        in_window = (time_s >= t_start) & (time_s <= t_end)
        if not np.any(in_window):
            continue
        leak_mask |= in_window
        rel = np.minimum(time_s[in_window] - t_start, t_end - time_s[in_window])
        env = np.clip(rel / 2.5, 0.25, 1.0)
        m_ve[in_window] *= 1.0 - drop_ve * env
        m_vo2[in_window] *= 1.0 - drop_vo2 * env
        m_vco2[in_window] *= 1.0 - drop_vco2 * env

    # Floor cumulative overlap so two overlapping leaks never collapse flow
    m_ve = np.maximum(0.80, m_ve)
    m_vo2 = np.maximum(0.82, m_vo2)
    m_vco2 = np.maximum(0.82, m_vco2)
    return m_ve, m_vo2, m_vco2, leak_mask


def simulate_spiro_test(
    protocol: SpiroStepProtocol | None = None,
    athlete: SpiroAthleteProfile | None = None,
    noise: SpiroNoiseModel | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> SpiroTestData:
    """Simulate a complete breath-by-breath cycling step test with coupled PetO2/PetCO2."""
    proto = protocol if protocol is not None else SpiroStepProtocol()
    ath = athlete if athlete is not None else SpiroAthleteProfile()
    nm = noise if noise is not None else SPIRO_NOISE_PRESETS["Typical Lab CPET (Erratic Drift + Light Leaks)"]
    gen = rng if rng is not None else np.random.default_rng(seed)

    time_s = _generate_breath_timestamps(proto, gen)
    power_w = np.asarray(proto.power_at_time(time_s), dtype=float)
    power_cont_w = np.asarray(proto.continuous_power_at_time(time_s), dtype=float)
    step_idx = proto.step_index_at_time(time_s)

    # Clean underlying 3-gas physiology (multi-channel kinetics + slow component)
    vo2_true, vco2_true, ve_true = _simulate_clean_kinetics(time_s, proto, ath)
    peto2_true_raw, petco2_true_raw = compute_end_tidal_pressures(
        vo2_true, vco2_true, ve_true, pio2_mmhg=ath.pio2_mmhg
    )
    peto2_true = np.asarray(peto2_true_raw, dtype=float)
    petco2_true = np.asarray(petco2_true_raw, dtype=float)

    # Optional CO2 analyzer channel lag relative to O2
    if nm.channel_lag_s > 0.0:
        vco2_base = np.interp(time_s - nm.channel_lag_s, time_s, vco2_true, left=vco2_true[0])
    else:
        vco2_base = vco2_true.copy()

    # Optional systematic CO2 calibration bias
    if nm.co2_bias_pct != 0.0:
        vco2_base = vco2_base * (1.0 + nm.co2_bias_pct / 100.0)

    # Soft-clipped non-periodic OU ventilatory drift + smaller independent gas-channel drift
    drift_vent = _simulate_ou_drift_and_sighs(time_s, nm.drift_amp, gen)
    drift_gas_o2 = _soft_clip(
        _simulate_ou_process(time_s, nm.drift_gas_amp, (25.0, 50.0), (60.0, 110.0), gen),
        limit=min(0.045, max(0.02, 2.5 * nm.drift_gas_amp)),
    ) if nm.drift_gas_amp > 0.0 else np.zeros_like(time_s)
    drift_gas_co2 = _soft_clip(
        _simulate_ou_process(time_s, nm.drift_gas_amp, (25.0, 50.0), (60.0, 110.0), gen),
        limit=min(0.045, max(0.02, 2.5 * nm.drift_gas_amp)),
    ) if nm.drift_gas_amp > 0.0 else np.zeros_like(time_s)

    # Ventilatory drift affects VE strongly, VCO2 moderately (CO2 washout), VO2 mildly
    f_drift_ve = np.clip(1.0 + 1.15 * drift_vent, 0.84, 1.18)
    f_drift_vco2 = np.clip(1.0 + 0.65 * drift_vent + drift_gas_co2, 0.88, 1.14)
    f_drift_vo2 = np.clip(1.0 + 0.35 * drift_vent + drift_gas_o2, 0.90, 1.12)

    # Sporadic asymmetric mask leakage (bounded)
    m_ve, m_vo2, m_vco2, leak_mask = _simulate_mask_leaks(time_s, nm.leak_rate_per_min, gen)

    # Breath-by-breath scatter: shared ventilatory jitter (with slight ratio imperfection)
    # separated from smaller independent O2/CO2 analyzer noise
    n = time_s.size
    eps_shared = (
        np.clip(gen.normal(0.0, nm.sigma_bbb_shared, size=n), -0.22, 0.24)
        if nm.sigma_bbb_shared > 0.0
        else np.zeros(n)
    )
    eps_ve = (
        np.clip(gen.normal(0.0, 0.45 * nm.sigma_bbb_gas, size=n), -0.05, 0.05)
        if nm.sigma_bbb_gas > 0.0
        else np.zeros(n)
    )
    eps_vo2 = (
        np.clip(gen.normal(0.0, nm.sigma_bbb_gas, size=n), -0.08, 0.08)
        if nm.sigma_bbb_gas > 0.0
        else np.zeros(n)
    )
    eps_vco2 = (
        np.clip(gen.normal(0.0, nm.sigma_bbb_gas, size=n), -0.08, 0.08)
        if nm.sigma_bbb_gas > 0.0
        else np.zeros(n)
    )

    ve_obs = np.maximum(6.0, ve_true * f_drift_ve * m_ve * (1.0 + eps_shared + eps_ve))
    vo2_obs = np.maximum(0.25, vo2_true * f_drift_vo2 * m_vo2 * (1.0 + 0.92 * eps_shared + eps_vo2))
    vco2_obs = np.maximum(0.20, vco2_base * f_drift_vco2 * m_vco2 * (1.0 + 0.96 * eps_shared + eps_vco2))

    # Physiologically coupled PetO2 & PetCO2 computed from observed gases + mild alveolar mixing jitter
    peto2_obs_raw, petco2_obs_raw = compute_end_tidal_pressures(
        vo2_obs, vco2_obs, ve_obs, pio2_mmhg=ath.pio2_mmhg
    )
    if nm.sigma_pet_mmhg > 0.0:
        peto2_obs = np.clip(
            np.asarray(peto2_obs_raw, dtype=float) + gen.normal(0.0, nm.sigma_pet_mmhg, size=n),
            68.0,
            138.0,
        )
        petco2_obs = np.clip(
            np.asarray(petco2_obs_raw, dtype=float) + gen.normal(0.0, 0.75 * nm.sigma_pet_mmhg, size=n),
            15.0,
            62.0,
        )
    else:
        peto2_obs = np.asarray(peto2_obs_raw, dtype=float)
        petco2_obs = np.asarray(petco2_obs_raw, dtype=float)

    fatmax_w, fatmax_g_h = ath.fatmax_true(
        p_min=float(proto.start_power_w),
        p_max=float(proto.step_powers[-1]),
    )

    return SpiroTestData(
        time_s=time_s,
        power_w=power_w,
        power_cont_w=power_cont_w,
        step_idx=step_idx,
        vo2_true=vo2_true,
        vco2_true=vco2_true,
        ve_true=ve_true,
        peto2_true=peto2_true,
        petco2_true=petco2_true,
        vo2_obs=vo2_obs,
        vco2_obs=vco2_obs,
        ve_obs=ve_obs,
        peto2_obs=peto2_obs,
        petco2_obs=petco2_obs,
        drift_trace=drift_vent,
        leak_mask=leak_mask,
        protocol=proto,
        athlete=ath,
        noise=nm,
        fatmax_true_w=fatmax_w,
        fatmax_true_g_h=fatmax_g_h,
        seed=seed,
    )
