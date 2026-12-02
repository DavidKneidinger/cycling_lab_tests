"""Synthetic cycling lactate curve generator, step-test protocols, and noise models.

Models a smooth, strictly convex physiological blood lactate curve featuring an
optional initial low-intensity dip (reflecting enhanced oxidative clearance above
resting baseline before anaerobic glycolysis accelerates), discretized by a
graded cycling ergometer step protocol with heteroscedastic measurement noise on
both mechanical power (x-axis) and capillary blood lactate (y-axis).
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


@dataclass(frozen=True)
class StepProtocol:
    """Graded cycling ergometer step-test protocol specification."""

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


@dataclass(frozen=True)
class NoiseModel:
    """Heteroscedastic measurement + biological noise model for power and lactate.

    Standard deviations combine an additive floor and a proportional CV in quadrature:
        sigma_P(P) = sqrt(power_abs_sd^2 + (power_rel_cv * P)^2)
        sigma_L(L) = sqrt(lac_abs_sd^2 + (lac_rel_cv * L)^2)
    """

    power_abs_sd: float = 3.0
    power_rel_cv: float = 0.015
    lac_abs_sd: float = 0.15
    lac_rel_cv: float = 0.05
    lac_floor: float = 0.10

    def __post_init__(self) -> None:
        if self.power_abs_sd < 0 or self.power_rel_cv < 0:
            raise ValueError("Power noise parameters must be non-negative.")
        if self.lac_abs_sd < 0 or self.lac_rel_cv < 0:
            raise ValueError("Lactate noise parameters must be non-negative.")
        if self.lac_floor <= 0:
            raise ValueError("lac_floor must be positive.")

    def power_sd(self, power: float | np.ndarray) -> float | np.ndarray:
        """Power measurement uncertainty sigma_P (W) at given power(s)."""
        p = np.asarray(power, dtype=float)
        val = np.hypot(self.power_abs_sd, self.power_rel_cv * p)
        if np.ndim(power) == 0:
            return float(val)
        return val

    def lactate_sd(self, lactate: float | np.ndarray) -> float | np.ndarray:
        """Lactate measurement uncertainty sigma_L (mmol/L) at given lactate(s)."""
        lac = np.asarray(lactate, dtype=float)
        val = np.hypot(self.lac_abs_sd, self.lac_rel_cv * lac)
        if np.ndim(lactate) == 0:
            return float(val)
        return val


@dataclass(frozen=True)
class StepTestData:
    """Single simulated (or observed) lactate step test dataset."""

    power_target: np.ndarray
    power_obs: np.ndarray
    power_sd: np.ndarray
    lac_true: np.ndarray
    lac_obs: np.ndarray
    lac_sd: np.ndarray
    power_sd_true: np.ndarray
    lac_sd_true: np.ndarray
    seed: int | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Return tabular stage-by-stage representation."""
        return pd.DataFrame(
            {
                "Stage": np.arange(1, len(self.power_target) + 1),
                "Target Power (W)": self.power_target,
                "Measured Power (W)": self.power_obs,
                "Power SD (W)": self.power_sd,
                "True Lactate (mmol/L)": self.lac_true,
                "Measured Lactate (mmol/L)": self.lac_obs,
                "Lactate SD (mmol/L)": self.lac_sd,
            }
        )


ATHLETE_PRESETS: dict[str, AthleteProfile] = {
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
    "Trained Amateur": StepProtocol(start_power=100.0, step_size=30.0, n_steps=10),
    "Elite / Pro": StepProtocol(start_power=140.0, step_size=35.0, n_steps=10),
    "Recreational": StepProtocol(start_power=70.0, step_size=25.0, n_steps=10),
}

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
    """Simulate one noisy lactate step test under classical Errors-in-Variables.

    Data generating process:
        P_true = protocol.powers
        L_true = athlete.true_lactate(P_true)
        P_obs  = P_true + N(0, sigma_P(P_true))
        L_obs  = max(lac_floor, L_true + N(0, sigma_L(L_true)))

    Parameters
    ----------
    athlete : AthleteProfile
        True underlying physiological curve.
    protocol : StepProtocol
        Step-test stage power grid.
    noise : NoiseModel
        Power and lactate uncertainty specification.
    seed : int | None
        Explicit seed for np.random.default_rng(seed) if `rng` is not supplied.
    oracle_sd : bool
        If False (default), reported error bars `power_sd` and `lac_sd` are
        evaluated at observed values (matching real lab knowledge). If True,
        they are evaluated at true values (useful for exact calibration tests).
    rng : np.random.Generator | None
        Optional pre-initialized generator (used inside Monte Carlo loops).
    """
    generator = rng if rng is not None else np.random.default_rng(seed)

    power_target = protocol.powers.copy()
    lac_true = np.asarray(athlete.true_lactate(power_target), dtype=float)

    power_sd_true = np.asarray(noise.power_sd(power_target), dtype=float)
    lac_sd_true = np.asarray(noise.lactate_sd(lac_true), dtype=float)

    power_noise = generator.normal(0.0, power_sd_true) if np.any(power_sd_true > 0) else np.zeros_like(power_target)
    lac_noise = generator.normal(0.0, lac_sd_true) if np.any(lac_sd_true > 0) else np.zeros_like(lac_true)

    power_obs = np.maximum(1.0, power_target + power_noise)
    lac_obs = np.maximum(noise.lac_floor, lac_true + lac_noise)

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
    )
