"""Synthetic cycling lactate curve generator, time-resolved step-test protocols, and device noise models.

Models a smooth, strictly convex physiological blood lactate curve featuring an
optional initial low-intensity dip (reflecting enhanced oxidative clearance above
resting baseline before anaerobic glycolysis accelerates), discretized on a Time
(s / min) + synced Power (W) staircase protocol with strictly test-related device
and sampling errors:
  1. Lactate Meter error (presets from Bonaventura et al., 2015)
  2. Ergometer Power Output error (±2% above 100 W / ±2 W below 100 W; Lode/Cyclus2 spec)
  3. Time of Measurement sampling error (seconds)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq


@dataclass(frozen=True)
class AthleteProfile:
    """Parametric true physiological blood lactate curve as a function of power.

    Curve model:
        L(P) = baseline_lac
               + dip_amplitude * exp(-(P - dip_ref_power) / dip_scale)
               + rise_amplitude * exp((P - rise_anchor_power) / rise_scale)

    Properties:
        - Smooth and infinitely differentiable (no artificial piecewise "kink").
        - Strictly convex for dip_amplitude >= 0 and rise_amplitude > 0.
        - Exhibits a realistic initial lactate dip whenever dip_amplitude > 0.
    """

    name: str = "Trained Amateur"
    baseline_lac: float = 0.70
    dip_amplitude: float = 0.45
    dip_ref_power: float = 100.0
    dip_scale: float = 50.0
    rise_amplitude: float = 0.30
    rise_anchor_power: float = 200.0
    rise_scale: float = 52.0

    def __post_init__(self) -> None:
        if self.baseline_lac <= 0:
            raise ValueError("baseline_lac must be positive.")
        if self.dip_amplitude < 0:
            raise ValueError("dip_amplitude must be non-negative.")
        if self.dip_scale <= 0 or self.rise_scale <= 0:
            raise ValueError("dip_scale and rise_scale must be positive.")
        if self.rise_amplitude <= 0:
            raise ValueError("rise_amplitude must be positive.")

    def true_lactate(self, power: float | np.ndarray) -> float | np.ndarray:
        """Evaluate true blood lactate (mmol/L) at power (Watts)."""
        p = np.asarray(power, dtype=float)
        dip_term = self.dip_amplitude * np.exp(-(p - self.dip_ref_power) / self.dip_scale)
        rise_term = self.rise_amplitude * np.exp((p - self.rise_anchor_power) / self.rise_scale)
        val = self.baseline_lac + dip_term + rise_term
        if np.ndim(power) == 0:
            return float(val)
        return val

    def true_derivative(self, power: float | np.ndarray) -> float | np.ndarray:
        """Evaluate exact analytical derivative dL/dP (mmol/L per Watt)."""
        p = np.asarray(power, dtype=float)
        dip_deriv = -(self.dip_amplitude / self.dip_scale) * np.exp(
            -(p - self.dip_ref_power) / self.dip_scale
        )
        rise_deriv = (self.rise_amplitude / self.rise_scale) * np.exp(
            (p - self.rise_anchor_power) / self.rise_scale
        )
        val = dip_deriv + rise_deriv
        if np.ndim(power) == 0:
            return float(val)
        return val

    def true_minimum(self, p_min: float = 0.0, p_max: float = 600.0) -> tuple[float, float]:
        """Return (power_at_min, lactate_at_min) over [p_min, p_max]."""
        if self.dip_amplitude == 0.0:
            return float(p_min), float(self.true_lactate(p_min))
        inv_sum = (1.0 / self.dip_scale) + (1.0 / self.rise_scale)
        rhs = (
            np.log((self.dip_amplitude * self.rise_scale) / (self.rise_amplitude * self.dip_scale))
            + (self.dip_ref_power / self.dip_scale)
            + (self.rise_anchor_power / self.rise_scale)
        )
        p_star = float(np.clip(rhs / inv_sum, p_min, p_max))
        return p_star, float(self.true_lactate(p_star))

    def true_power_at_lactate(
        self, target_lac: float, p_min: float = 50.0, p_max: float = 600.0
    ) -> float | None:
        """Find exact power on the rising branch where L_true(P) == target_lac."""
        p_at_min, l_min = self.true_minimum(p_min=p_min, p_max=p_max)
        l_max = float(self.true_lactate(p_max))
        if target_lac < l_min or target_lac > l_max:
            return None
        if np.isclose(target_lac, l_min, atol=1e-12):
            return p_at_min
        return float(
            brentq(lambda p: float(self.true_lactate(p)) - target_lac, p_at_min, p_max)
        )


STEP_DURATION_PRESETS_S: tuple[int, ...] = (60, 120, 180, 240, 300, 360, 480)


@dataclass(frozen=True)
class StepProtocol:
    """Graded cycling ergometer step-test protocol specification on a Time + Power grid."""

    start_power: float = 100.0
    step_size: float = 30.0
    n_steps: int = 10
    step_duration_min: float = 3.0

    def __post_init__(self) -> None:
        if self.start_power <= 0:
            raise ValueError("start_power must be positive.")
        if self.step_size <= 0:
            raise ValueError("step_size must be positive.")
        if self.n_steps < 6:
            raise ValueError("n_steps must be at least 6 to support two >=3-point linear fits.")
        if self.step_duration_min <= 0:
            raise ValueError("step_duration_min must be positive.")

    @classmethod
    def from_power_range(
        cls,
        start_power_w: float = 110.0,
        max_power_w: float = 440.0,
        step_increment_w: float = 30.0,
        step_duration_s: float = 180.0,
    ) -> StepProtocol:
        """Construct protocol from start/max power, step increment, and step duration in seconds."""
        if max_power_w <= start_power_w:
            raise ValueError("max_power_w must exceed start_power_w.")
        n_steps = max(6, int(np.floor((max_power_w - start_power_w) / step_increment_w + 1e-9)) + 1)
        return cls(
            start_power=float(start_power_w),
            step_size=float(step_increment_w),
            n_steps=n_steps,
            step_duration_min=float(step_duration_s) / 60.0,
        )

    @property
    def powers(self) -> np.ndarray:
        """Stage target powers in Watts."""
        return self.start_power + np.arange(self.n_steps, dtype=float) * self.step_size

    @property
    def min_power(self) -> float:
        return float(self.start_power)

    @property
    def max_power(self) -> float:
        return float(self.start_power + (self.n_steps - 1) * self.step_size)

    @property
    def step_duration_s(self) -> float:
        return float(self.step_duration_min * 60.0)

    @property
    def stage_start_times_s(self) -> np.ndarray:
        return np.arange(self.n_steps, dtype=float) * self.step_duration_s

    @property
    def stage_end_times_s(self) -> np.ndarray:
        return (np.arange(self.n_steps, dtype=float) + 1.0) * self.step_duration_s

    @property
    def stage_end_times_min(self) -> np.ndarray:
        return self.stage_end_times_s / 60.0

    @property
    def total_duration_s(self) -> float:
        return float(self.n_steps * self.step_duration_s)

    @property
    def total_duration_min(self) -> float:
        return float(self.total_duration_s / 60.0)

    def power_to_time_s(self, power: float | np.ndarray) -> float | np.ndarray:
        """Affine mapping from nominal stage power (W) to nominal end-of-step time (s)."""
        p = np.asarray(power, dtype=float)
        t = self.step_duration_s * (1.0 + (p - self.start_power) / self.step_size)
        if np.ndim(power) == 0:
            return float(t)
        return t

    def time_s_to_power(self, time_s: float | np.ndarray) -> float | np.ndarray:
        """Inverse affine mapping from end-of-step time (s) to nominal power (W)."""
        t = np.asarray(time_s, dtype=float)
        p = self.start_power + self.step_size * (t / self.step_duration_s - 1.0)
        if np.ndim(time_s) == 0:
            return float(p)
        return p

    def staircase_trace(
        self, stage_powers: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (time_s, power_w) vertices for crisp step-function staircase plotting."""
        p = self.powers if stage_powers is None else np.asarray(stage_powers, dtype=float)
        t_starts = self.stage_start_times_s
        t_ends = self.stage_end_times_s
        t_out = np.empty(2 * len(p), dtype=float)
        p_out = np.empty(2 * len(p), dtype=float)
        t_out[0::2] = t_starts
        t_out[1::2] = t_ends
        p_out[0::2] = p
        p_out[1::2] = p
        return t_out, p_out


LACTATE_METER_PRESETS: dict[str, dict[str, float]] = {
    "Portable handheld meter (typical)": {"lac_abs_sd": 0.15, "lac_rel_cv": 0.035},
    "Lab reference analyzer": {"lac_abs_sd": 0.05, "lac_rel_cv": 0.015},
    "Custom": {"lac_abs_sd": 0.15, "lac_rel_cv": 0.035},
}


@dataclass(frozen=True)
class NoiseModel:
    """Strictly test-related measurement device & sampling error model.

    Supports both:
      1. Physical 3-source device spec (`ergometer_spec=True`, default via `from_device_spec`):
         - Lactate Meter error (Bonaventura et al., 2015):
             sigma_meter(L) = sqrt(lac_abs_sd^2 + (lac_rel_cv * L)^2)
         - Ergometer Power Output error (Lode Excalibur Sport & Cyclus2 spec):
             sigma_P(P) = power_rel_cv * max(100.0, P)
             (e.g., ±2% above 100 W, ±2 W below 100 W when power_rel_cv = 0.02)
         - Time of Measurement sampling error:
             sigma_t = time_sd_s (seconds)
      2. General quadrature form (`ergometer_spec=False`, preserved for backward compatibility):
         - sigma_P(P) = sqrt(power_abs_sd^2 + (power_rel_cv * P)^2)
         - sigma_L(L) = sqrt(lac_abs_sd^2 + (lac_rel_cv * L)^2)
    """

    power_abs_sd: float = 3.0
    power_rel_cv: float = 0.015
    lac_abs_sd: float = 0.15
    lac_rel_cv: float = 0.05
    lac_floor: float = 0.10
    time_sd_s: float = 0.0
    ergometer_spec: bool = False

    def __post_init__(self) -> None:
        if self.power_abs_sd < 0 or self.power_rel_cv < 0:
            raise ValueError("Power noise parameters must be non-negative.")
        if self.lac_abs_sd < 0 or self.lac_rel_cv < 0:
            raise ValueError("Lactate noise parameters must be non-negative.")
        if self.time_sd_s < 0:
            raise ValueError("time_sd_s must be non-negative.")
        if self.lac_floor <= 0:
            raise ValueError("lac_floor must be positive.")

    @classmethod
    def from_device_spec(
        cls,
        lac_abs_sd: float = 0.15,
        lac_rel_cv: float = 0.035,
        ergometer_error_pct: float = 2.0,
        time_sd_s: float = 5.0,
        lac_floor: float = 0.10,
    ) -> NoiseModel:
        """Build strictly physical test-related device/sampling error model."""
        return cls(
            power_abs_sd=0.0,
            power_rel_cv=float(ergometer_error_pct) / 100.0,
            lac_abs_sd=float(lac_abs_sd),
            lac_rel_cv=float(lac_rel_cv),
            lac_floor=float(lac_floor),
            time_sd_s=float(time_sd_s),
            ergometer_spec=True,
        )

    def power_sd(self, power: float | np.ndarray) -> float | np.ndarray:
        """Ergometer power uncertainty sigma_P (W) at given power(s)."""
        p = np.asarray(power, dtype=float)
        if self.ergometer_spec:
            # Lode Excalibur Sport & Cyclus2 spec: ±pct above 100 W, ±(pct*100) W below 100 W
            val = self.power_rel_cv * np.maximum(100.0, p)
        else:
            val = np.hypot(self.power_abs_sd, self.power_rel_cv * p)
        if np.ndim(power) == 0:
            return float(val)
        return val

    def lactate_sd(self, lactate: float | np.ndarray) -> float | np.ndarray:
        """Lactate meter uncertainty sigma_L (mmol/L) at given lactate(s)."""
        lac = np.asarray(lactate, dtype=float)
        val = np.hypot(self.lac_abs_sd, self.lac_rel_cv * lac)
        if np.ndim(lactate) == 0:
            return float(val)
        return val


@dataclass(frozen=True)
class StepTestData:
    """Single simulated (or observed) lactate step test dataset with Time & Power coordinates."""

    power_target: np.ndarray
    power_obs: np.ndarray
    power_sd: np.ndarray
    lac_true: np.ndarray
    lac_obs: np.ndarray
    lac_sd: np.ndarray
    power_sd_true: np.ndarray
    lac_sd_true: np.ndarray
    seed: int | None = None
    time_target_s: np.ndarray | None = None
    time_obs_s: np.ndarray | None = None
    time_sd_s: np.ndarray | None = None
    power_actual: np.ndarray | None = None
    step_duration_s: float = 180.0

    @property
    def stage_time_target_s(self) -> np.ndarray:
        if self.time_target_s is not None:
            return self.time_target_s
        return (np.arange(len(self.power_target), dtype=float) + 1.0) * self.step_duration_s

    @property
    def stage_time_obs_s(self) -> np.ndarray:
        if self.time_obs_s is not None:
            return self.time_obs_s
        return self.stage_time_target_s

    @property
    def stage_time_sd_s(self) -> np.ndarray:
        if self.time_sd_s is not None:
            return self.time_sd_s
        return np.zeros_like(self.power_target)

    @property
    def stage_power_actual(self) -> np.ndarray:
        if self.power_actual is not None:
            return self.power_actual
        return self.power_obs

    def to_dataframe(self) -> pd.DataFrame:
        """Return tabular stage-by-stage representation including Time and Power."""
        return pd.DataFrame(
            {
                "Stage": np.arange(1, len(self.power_target) + 1),
                "Nominal Time (min)": self.stage_time_target_s / 60.0,
                "Sampled Time (min)": self.stage_time_obs_s / 60.0,
                "Timing SD (s)": self.stage_time_sd_s,
                "Target Power (W)": self.power_target,
                "Delivered Power (W)": self.stage_power_actual,
                "Power SD (W)": self.power_sd,
                "True Lactate (mmol/L)": self.lac_true,
                "Measured Lactate (mmol/L)": self.lac_obs,
                "Lactate SD (mmol/L)": self.lac_sd,
            }
        )


ATHLETE_PRESETS: dict[str, AthleteProfile] = {
    "Competitive Cyclist (MLSS ~320 W)": AthleteProfile(
        name="Competitive Cyclist (MLSS ~320 W)",
        baseline_lac=0.75,
        dip_amplitude=0.45,
        dip_ref_power=110.0,
        dip_scale=50.0,
        rise_amplitude=0.45,
        rise_anchor_power=215.0,
        rise_scale=64.0,
    ),
    "Trained Amateur": AthleteProfile(
        name="Trained Amateur",
        baseline_lac=0.70,
        dip_amplitude=0.45,
        dip_ref_power=100.0,
        dip_scale=50.0,
        rise_amplitude=0.30,
        rise_anchor_power=200.0,
        rise_scale=52.0,
    ),
    "Elite / Pro": AthleteProfile(
        name="Elite / Pro",
        baseline_lac=0.65,
        dip_amplitude=0.45,
        dip_ref_power=140.0,
        dip_scale=55.0,
        rise_amplitude=0.30,
        rise_anchor_power=290.0,
        rise_scale=55.0,
    ),
    "Recreational": AthleteProfile(
        name="Recreational",
        baseline_lac=0.75,
        dip_amplitude=0.40,
        dip_ref_power=70.0,
        dip_scale=45.0,
        rise_amplitude=0.30,
        rise_anchor_power=140.0,
        rise_scale=45.0,
    ),
}

PROTOCOL_PRESETS: dict[str, StepProtocol] = {
    "Competitive Cyclist (MLSS ~320 W)": StepProtocol(
        start_power=110.0, step_size=30.0, n_steps=12, step_duration_min=3.0
    ),
    "Trained Amateur": StepProtocol(start_power=100.0, step_size=30.0, n_steps=10, step_duration_min=3.0),
    "Elite / Pro": StepProtocol(start_power=140.0, step_size=35.0, n_steps=10, step_duration_min=3.0),
    "Recreational": StepProtocol(start_power=70.0, step_size=25.0, n_steps=10, step_duration_min=3.0),
}

# Preserved for backward compatibility with existing tests; UI uses the 3 physical device controls.
NOISE_PRESETS: dict[str, NoiseModel] = {
    "Standard Field / Handheld Analyzer": NoiseModel(
        power_abs_sd=3.0,
        power_rel_cv=0.015,
        lac_abs_sd=0.15,
        lac_rel_cv=0.05,
    ),
    "Lab Reference (Biosen + Ergometer)": NoiseModel(
        power_abs_sd=1.5,
        power_rel_cv=0.010,
        lac_abs_sd=0.08,
        lac_rel_cv=0.025,
    ),
    "Noisy Field / Sweat Contamination": NoiseModel(
        power_abs_sd=5.0,
        power_rel_cv=0.025,
        lac_abs_sd=0.25,
        lac_rel_cv=0.08,
    ),
}


def simulate_step_test(
    athlete: AthleteProfile,
    protocol: StepProtocol,
    noise: NoiseModel,
    seed: int | None = None,
    oracle_sd: bool = False,
    rng: np.random.Generator | None = None,
) -> StepTestData:
    """Simulate one noisy lactate step test on a static underlying curve.

    In physical device-spec mode (`noise.ergometer_spec=True`):
      - Ergometer delivers actual power P_actual = P_target + N(0, sigma_P_erg^2).
      - Athlete's static physiological lactate is evaluated at P_actual.
      - Blood drop is taken at t_obs = t_target + N(0, sigma_t^2).
      - Handheld/lab meter reads L_obs = max(floor, L(P_actual) + N(0, sigma_meter^2)).
      - Effective x-uncertainty propagates both ergometer power error and timing jitter
        into ODR cleanly.

    In legacy mode (`noise.ergometer_spec=False`):
      - Classical Errors-in-Variables: P_obs = P_target + N(0, sigma_P), L_obs = L(P_target) + N(0, sigma_L).
    """
    generator = rng if rng is not None else np.random.default_rng(seed)

    power_target = protocol.powers.copy()
    time_target_s = protocol.stage_end_times_s.copy()
    time_sd_arr = np.full_like(time_target_s, float(noise.time_sd_s))

    if noise.ergometer_spec:
        power_sd_erg = np.asarray(noise.power_sd(power_target), dtype=float)
        power_noise = (
            generator.normal(0.0, power_sd_erg) if np.any(power_sd_erg > 0) else np.zeros_like(power_target)
        )
        power_actual = np.maximum(1.0, power_target + power_noise)

        # True static lactate evaluated at actual ergometer-delivered power
        lac_true_nominal = np.asarray(athlete.true_lactate(power_target), dtype=float)
        lac_true_actual = np.asarray(athlete.true_lactate(power_actual), dtype=float)
        lac_sd_true = np.asarray(noise.lactate_sd(lac_true_actual), dtype=float)
        lac_noise = (
            generator.normal(0.0, lac_sd_true) if np.any(lac_sd_true > 0) else np.zeros_like(lac_true_actual)
        )
        lac_obs = np.maximum(noise.lac_floor, lac_true_actual + lac_noise)

        # Sampling time jitter in seconds
        time_noise_s = (
            generator.normal(0.0, noise.time_sd_s, size=len(time_target_s))
            if noise.time_sd_s > 0.0
            else np.zeros_like(time_target_s)
        )
        time_obs_s = np.maximum(1.0, time_target_s + time_noise_s)

        # Equivalent nominal power coordinate incorporating timing offset along the step ramp
        power_per_sec = protocol.step_size / protocol.step_duration_s
        power_obs = np.maximum(1.0, power_target + time_noise_s * power_per_sec)
        time_power_equiv_sd = time_sd_arr * power_per_sec
        power_sd_true = np.hypot(power_sd_erg, time_power_equiv_sd)

        if oracle_sd:
            power_sd = power_sd_true.copy()
            lac_sd = lac_sd_true.copy()
        else:
            power_sd = np.hypot(np.asarray(noise.power_sd(power_target), dtype=float), time_power_equiv_sd)
            lac_sd = np.asarray(noise.lactate_sd(lac_obs), dtype=float)

        return StepTestData(
            power_target=power_target,
            power_obs=power_obs,
            power_sd=power_sd,
            lac_true=lac_true_nominal,
            lac_obs=lac_obs,
            lac_sd=lac_sd,
            power_sd_true=power_sd_true,
            lac_sd_true=lac_sd_true,
            seed=seed,
            time_target_s=time_target_s,
            time_obs_s=time_obs_s,
            time_sd_s=time_sd_arr,
            power_actual=power_actual,
            step_duration_s=protocol.step_duration_s,
        )

    # Legacy classical Errors-in-Variables mode
    lac_true = np.asarray(athlete.true_lactate(power_target), dtype=float)
    power_sd_true = np.asarray(noise.power_sd(power_target), dtype=float)
    lac_sd_true = np.asarray(noise.lactate_sd(lac_true), dtype=float)

    power_noise = generator.normal(0.0, power_sd_true) if np.any(power_sd_true > 0) else np.zeros_like(power_target)
    lac_noise = generator.normal(0.0, lac_sd_true) if np.any(lac_sd_true > 0) else np.zeros_like(lac_true)

    power_obs = np.maximum(1.0, power_target + power_noise)
    lac_obs = np.maximum(noise.lac_floor, lac_true + lac_noise)

    time_noise_s = (
        generator.normal(0.0, noise.time_sd_s, size=len(time_target_s))
        if noise.time_sd_s > 0.0
        else np.zeros_like(time_target_s)
    )
    time_obs_s = np.maximum(1.0, time_target_s + time_noise_s)

    if oracle_sd:
        power_sd = power_sd_true.copy()
        lac_sd = lac_sd_true.copy()
    else:
        power_sd = np.asarray(noise.power_sd(power_obs), dtype=float)
        lac_sd = np.asarray(noise.lactate_sd(lac_obs), dtype=float)

    return StepTestData(
        power_target=power_target,
        power_obs=power_obs,
        power_sd=power_sd,
        lac_true=lac_true,
        lac_obs=lac_obs,
        lac_sd=lac_sd,
        power_sd_true=power_sd_true,
        lac_sd_true=lac_sd_true,
        seed=seed,
        time_target_s=time_target_s,
        time_obs_s=time_obs_s,
        time_sd_s=time_sd_arr,
        power_actual=power_obs.copy(),
        step_duration_s=protocol.step_duration_s,
    )
