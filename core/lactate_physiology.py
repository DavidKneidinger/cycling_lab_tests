"""Module 1 Part B: Purely test-related domain-separated physiological lactate kinetics & efflux lag.

Models continuous 1-second capillary blood lactate L_blood(t) across cycling step tests using
ONLY established, test-related physiological mechanisms (strictly excluding day-to-day biological
variation such as glycogen depletion, hydration, or sleep):

1. Domain-separated intramuscular lactate dynamics:
   - Zone 1 (Below LT1, Moderate, P <= P_LT1):
     "Early lactate" transient overshoot from faster glycolytic activation (tau_glyc ~ 10 s)
     than mitochondrial VO2 kinetics (tau_O2 ~ 30 s) at step onset (di Prampero, 1981),
     followed by exponential clearance/settling (z1_settle_tau_s).
   - Zone 2 (LT1 < P <= MLSS, Heavy):
     Slow equilibration toward an elevated true steady state L_ss(P) (z2_equil_tau_s ~ 240 s),
     which remains incomplete during short 1-3 min steps (Foxdal et al., 1996; Jamnick et al., 2018).
   - Zone 3 (P > MLSS, Severe):
     No steady state exists (Jones et al., 2019; Foxdal et al., 1996): continuous accumulation
     at a rate proportional to excess power above MLSS:
       dL_prod/dt proportional to alpha_sev * ((P - P_MLSS) / 30 W)^gamma.

2. Established intensity-dependent muscle-to-capillary transport lag (single established model):
   dL_blood/dt = (L_muscle(t) - L_blood(t)) / tau_lag(P)
   tau_lag(P)  = tau_lag_base + delta_tau_efflux * sigmoid((P - P_MLSS) / 45 W)
   Reflecting saturable sarcolemmal efflux ("translocation hindrance"; Jorfeldt et al., 1978)
   and work-rate-dependent decline in exchange velocity constant gamma_1 (Freund et al., 1986,
   1989; Goodwin et al., 2007).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from core.fitting import (
    CovMode,
    FitMethod,
    IntervalMode,
    SplitMode,
    find_best_split,
    fit_piecewise_linear,
)
from core.generator import NoiseModel, StepProtocol, StepTestData
from core.lt1 import detect_lt1

DomainName = Literal["zone1", "zone2", "zone3"]


@dataclass(frozen=True)
class PhysiologyParams:
    """Domain-separated physiological parameters for Part B (strictly test-related)."""

    # True physiological domain boundaries
    lt1_true_w: float = 230.0
    mlss_true_w: float = 320.0

    # Baseline and steady-state anchors (mmol/L)
    resting_lac: float = 1.05
    z1_baseline_lac: float = 0.95
    lt1_ss_lac: float = 1.35
    mlss_ss_lac: float = 3.20

    # Zone 1 (< LT1): Early-lactate transient overshoot & settling (di Prampero, 1981)
    z1_overshoot_mmol: float = 0.30
    z1_settle_tau_s: float = 150.0
    tau_glyc_s: float = 10.0
    tau_vo2_s: float = 30.0

    # Zone 2 (LT1 - MLSS): Slow heavy-domain equilibration (Foxdal et al., 1996)
    z2_equil_tau_s: float = 240.0
    z2_early_transient_mmol: float = 0.10

    # Zone 3 (> MLSS): Continuous severe-domain accumulation (Jones et al., 2019)
    z3_drift_rate_per_min: float = 0.45
    z3_power_exponent: float = 1.15
    lac_ceiling_mmol: float = 18.0

    # Established muscle-to-capillary efflux lag (Jorfeldt 1978; Freund 1986, 1989; Goodwin 2007)
    tau_lag_base_s: float = 40.0
    delta_tau_efflux_s: float = 90.0
    lag_transition_width_w: float = 45.0

    def __post_init__(self) -> None:
        if self.lt1_true_w <= 0 or self.mlss_true_w <= self.lt1_true_w:
            raise ValueError("Require 0 < lt1_true_w < mlss_true_w.")
        if self.z1_overshoot_mmol < 0:
            raise ValueError("z1_overshoot_mmol must be non-negative.")
        if self.z1_settle_tau_s <= 0 or self.z2_equil_tau_s <= 0:
            raise ValueError("Time constants must be strictly positive.")
        if self.z3_drift_rate_per_min <= 0:
            raise ValueError("z3_drift_rate_per_min must be strictly positive.")
        if self.tau_lag_base_s <= 0 or self.delta_tau_efflux_s < 0:
            raise ValueError("Lag parameters must be valid (tau_lag_base_s > 0, delta_tau_efflux_s >= 0).")

    def domain_of_power(self, power_w: float) -> DomainName:
        if power_w <= self.lt1_true_w:
            return "zone1"
        if power_w <= self.mlss_true_w:
            return "zone2"
        return "zone3"

    def tau_lag(self, power_w: float | np.ndarray) -> float | np.ndarray:
        """Established intensity-dependent muscle-to-capillary lag time constant (s)."""
        p = np.asarray(power_w, dtype=float)
        z = np.clip((p - self.mlss_true_w) / self.lag_transition_width_w, -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        val = self.tau_lag_base_s + self.delta_tau_efflux_s * sig
        if np.ndim(power_w) == 0:
            return float(val)
        return val

    def steady_state_lactate(self, power_w: float | np.ndarray) -> float | np.ndarray:
        """True metabolic steady-state lactate L_ss(P) for P <= MLSS (returns NaN for P > MLSS)."""
        p = np.asarray(power_w, dtype=float)
        out = np.full_like(p, np.nan, dtype=float)

        # Zone 1: low flat/slightly rising aerobic baseline up to LT1
        m1 = p <= self.lt1_true_w
        if np.any(m1):
            p_ref_low = max(60.0, self.lt1_true_w - 110.0)
            u = np.clip((p[m1] - p_ref_low) / max(1.0, self.lt1_true_w - p_ref_low), 0.0, 1.0)
            out[m1] = self.z1_baseline_lac + (self.lt1_ss_lac - self.z1_baseline_lac) * (u ** 2)

        # Zone 2: smoothly convex elevated steady state between LT1 and MLSS
        m2 = (p > self.lt1_true_w) & (p <= self.mlss_true_w)
        if np.any(m2):
            v = (p[m2] - self.lt1_true_w) / max(1.0, self.mlss_true_w - self.lt1_true_w)
            out[m2] = self.lt1_ss_lac + (self.mlss_ss_lac - self.lt1_ss_lac) * (0.35 * v + 0.65 * (v ** 2))

        if np.ndim(power_w) == 0:
            return float(out)
        return out

    def severe_drift_rate_per_s(self, power_w: float | np.ndarray) -> float | np.ndarray:
        """Net severe-domain lactate accumulation rate (mmol/L/s) for P > MLSS (0 below MLSS)."""
        p = np.asarray(power_w, dtype=float)
        excess = np.maximum(0.0, p - self.mlss_true_w)
        rate_per_min = self.z3_drift_rate_per_min * ((excess / 30.0) ** self.z3_power_exponent)
        val = rate_per_min / 60.0
        if np.ndim(power_w) == 0:
            return float(val)
        return val

    def static_reference_lactate(
        self,
        power_w: float | np.ndarray,
        ref_severe_min: float = 4.0,
    ) -> float | np.ndarray:
        """Zero-lag, zero-kinetics static idealized curve anchored to true LT1 & MLSS.

        Used as the apples-to-apples Part A static baseline in B3 (Part A only vs. Part A + Part B):
        - P <= MLSS: gentle aerobic/heavy curve anchored at LT1 (~1.40 mmol/L) and MLSS (~2.25 mmol/L).
        - P >  MLSS: immediate turnpoint right at MLSS so noiseless piecewise LT2 sits directly
          at true MLSS (~320 W) with ~0 W systematic protocol bias.
        """
        p = np.asarray(power_w, dtype=float)
        out = np.empty_like(p, dtype=float)
        mlss_anchor = 2.25
        below = p <= self.mlss_true_w
        if np.any(below):
            p_b = p[below]
            u1 = np.clip((p_b - self.lt1_true_w) / max(1.0, self.mlss_true_w - self.lt1_true_w), 0.0, 1.0)
            base_b = self.z1_baseline_lac + (self.lt1_ss_lac - self.z1_baseline_lac) * np.clip(
                (p_b - max(60.0, self.lt1_true_w - 80.0)) / 80.0, 0.0, 1.0
            ) ** 2
            heavy_b = self.lt1_ss_lac + (mlss_anchor - self.lt1_ss_lac) * u1
            dip_b = 0.22 * np.exp(-np.maximum(0.0, p_b - 90.0) / 35.0)
            out[below] = np.where(p_b <= self.lt1_true_w, base_b + dip_b, heavy_b)
        above = ~below
        if np.any(above):
            excess = p[above] - self.mlss_true_w
            rise = ref_severe_min * self.z3_drift_rate_per_min * (
                (excess / 30.0) ** self.z3_power_exponent
            )
            out[above] = mlss_anchor + rise
        if np.ndim(power_w) == 0:
            return float(out)
        return out


@dataclass(frozen=True)
class ZoneStepTrace:
    """Continuous 0–10 min constant-load response in one physiological intensity domain."""

    zone: DomainName
    label: str
    power_w: float
    tau_lag_s: float
    time_s: np.ndarray
    lac_muscle: np.ndarray
    lac_blood: np.ndarray
    lac_ss_target: float | None


@dataclass(frozen=True)
class PhysiologicalStepTestResult:
    """Continuous 1-second ODE simulation of a full incremental cycling step test."""

    protocol: StepProtocol
    phys: PhysiologyParams
    time_s: np.ndarray
    power_w: np.ndarray
    lac_muscle: np.ndarray
    lac_blood: np.ndarray
    stage_target_power: np.ndarray
    stage_actual_power: np.ndarray
    stage_nom_time_s: np.ndarray
    stage_sample_time_s: np.ndarray
    stage_lac_blood_at_nom: np.ndarray
    stage_lac_blood_sampled: np.ndarray
    stage_lac_obs: np.ndarray
    stage_lac_sd: np.ndarray
    stage_power_sd: np.ndarray
    stage_time_sd_s: np.ndarray
    seed: int | None = None

    def to_step_test_data(self) -> StepTestData:
        """Convert end-of-step samples to StepTestData for LT1/LT2 analysis and plotting."""
        return StepTestData(
            power_target=self.stage_target_power.copy(),
            power_obs=self.stage_target_power.copy(),
            power_sd=self.stage_power_sd.copy(),
            lac_true=self.stage_lac_blood_at_nom.copy(),
            lac_obs=self.stage_lac_obs.copy(),
            lac_sd=self.stage_lac_sd.copy(),
            power_sd_true=self.stage_power_sd.copy(),
            lac_sd_true=self.stage_lac_sd.copy(),
            seed=self.seed,
            time_target_s=self.stage_nom_time_s.copy(),
            time_obs_s=self.stage_sample_time_s.copy(),
            time_sd_s=self.stage_time_sd_s.copy(),
            power_actual=self.stage_actual_power.copy(),
            step_duration_s=self.protocol.step_duration_s,
        )


@dataclass(frozen=True)
class StepDurationSweepResult:
    """Summary of how protocol step duration (1–8 min) shifts detected LT1 & LT2 vs. true MLSS."""

    durations_s: np.ndarray
    lt1_powers_nom: np.ndarray
    lt2_powers_nom: np.ndarray
    lt2_powers_early: np.ndarray
    lt2_powers_late: np.ndarray
    lt1_powers_early: np.ndarray
    lt1_powers_late: np.ndarray
    timing_offset_s: float
    lt1_method: str
    phys: PhysiologyParams
    simulations: dict[int, PhysiologicalStepTestResult]


@dataclass(frozen=True)
class CombinedMCSummary:
    """Summary statistics for one track (Part A only or Part A + Part B) in B3."""

    label: str
    lt1_samples: np.ndarray
    lt2_samples: np.ndarray
    n_total: int
    n_valid_lt1: int
    n_valid_lt2: int
    n_degenerate_lt2: int
    lt1_mean: float
    lt1_sd: float
    lt1_ci95: tuple[float, float]
    lt1_width95: float
    lt1_bias: float
    lt2_mean: float
    lt2_sd: float
    lt2_ci95: tuple[float, float]
    lt2_width95: float
    lt2_bias: float
    lt2_rmse: float


@dataclass(frozen=True)
class CombinedTestMCResult:
    """Side-by-side purely test-related Monte Carlo: Part A only vs. Part A + Part B."""

    protocol: StepProtocol
    phys: PhysiologyParams
    noise: NoiseModel
    part_a: CombinedMCSummary
    part_ab: CombinedMCSummary
    lt1_method: str
    split_mode: SplitMode
    n_sim: int
    seed: int | None


def _overshoot_impulse_amplitude(overshoot_mmol: float, tau_rise: float, tau_settle: float) -> float:
    """Scale bi-exponential impulse A0 so peak of E(t) equals `overshoot_mmol`."""
    if overshoot_mmol <= 0.0:
        return 0.0
    if abs(tau_settle - tau_rise) < 1e-6:
        return overshoot_mmol * np.e
    ratio = tau_rise / tau_settle
    peak_factor = ratio ** (tau_rise / (tau_settle - tau_rise))
    return float(overshoot_mmol / max(peak_factor, 1e-6))


def _integrate_compartment_ode(
    power_series: np.ndarray,
    phys: PhysiologyParams,
    m0: float,
    b0: float,
    initial_step_delta_w: float = 0.0,
    dt: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate muscle M(t), early-lactate transient E(t), and capillary L_blood(t) at 1-s resolution."""
    n = len(power_series)
    lac_muscle = np.empty(n, dtype=float)
    lac_blood = np.empty(n, dtype=float)

    tau_rise = max(5.0, phys.tau_vo2_s - phys.tau_glyc_s)  # ~20 s reflecting O2-deficit gap
    tau_settle = phys.z1_settle_tau_s
    tau_z2 = phys.z2_equil_tau_s
    tau_z1_core = 90.0
    decay_a = float(np.exp(-dt / tau_rise))
    decay_e = float(np.exp(-dt / tau_settle))
    e_transfer = 0.5 * (1.0 + decay_e)
    alpha_z1 = 1.0 - float(np.exp(-dt / tau_z1_core))
    alpha_z2 = 1.0 - float(np.exp(-dt / tau_z2))
    ceil_span = max(2.0, phys.lac_ceiling_mmol - phys.mlss_ss_lac)

    m = float(m0)
    b = float(b0)
    a_state = 0.0
    e_state = 0.0

    # Rest-to-exercise onset impulse at t=0
    if initial_step_delta_w > 0.0:
        dom0 = phys.domain_of_power(float(power_series[0]))
        scale = float(np.clip(initial_step_delta_w / 30.0, 0.5, 1.5))
        if dom0 == "zone1":
            amp = phys.z1_overshoot_mmol * scale
            a_state += _overshoot_impulse_amplitude(amp * 1.25, tau_rise, tau_settle)
        elif dom0 == "zone2":
            amp = phys.z2_early_transient_mmol * scale
            a_state += _overshoot_impulse_amplitude(amp * 1.15, tau_rise, min(tau_settle, 120.0))

    lac_muscle[0] = m + e_state
    lac_blood[0] = b

    prev_p = float(power_series[0])
    for i in range(1, n):
        p_now = float(power_series[i])
        dp = p_now - prev_p
        dom = phys.domain_of_power(p_now)

        # Subsequent step-onset O2-deficit pulse (primed aerobic system -> attenuated vs rest-to-work)
        if dp > 1.0:
            scale = float(np.clip(dp / 30.0, 0.5, 1.5))
            if dom == "zone1":
                amp = 0.35 * phys.z1_overshoot_mmol * scale
                a_state += _overshoot_impulse_amplitude(amp * 1.20, tau_rise, tau_settle)
            elif dom == "zone2":
                amp = phys.z2_early_transient_mmol * scale
                a_state += _overshoot_impulse_amplitude(amp * 1.10, tau_rise, min(tau_settle, 120.0))

        # Early-lactate bi-exponential transient (A -> E -> cleared)
        a_next = a_state * decay_a
        e_state = e_state * decay_e + (a_state - a_next) * e_transfer
        a_state = a_next

        # Core intramuscular lactate state M(t) by intensity domain
        if dom == "zone1":
            target = float(phys.steady_state_lactate(p_now))
            m = m + alpha_z1 * (target - m)
        elif dom == "zone2":
            target = float(phys.steady_state_lactate(p_now))
            m = m + alpha_z2 * (target - m)
        else:
            # Zone 3 (> MLSS): NO steady state — climb past MLSS_ss + continuous severe accumulation
            if m < phys.mlss_ss_lac:
                m = m + alpha_z2 * (phys.mlss_ss_lac - m)
            headroom = max(0.05, 1.0 - max(0.0, m - phys.mlss_ss_lac) / ceil_span)
            m = m + float(phys.severe_drift_rate_per_s(p_now)) * headroom * dt

        l_mus = max(0.10, m + e_state)

        # Established muscle-to-capillary transport lag compartment
        tau_l = float(phys.tau_lag(p_now))
        alpha_b = 1.0 - float(np.exp(-dt / tau_l))
        b = b + alpha_b * (l_mus - b)

        lac_muscle[i] = l_mus
        lac_blood[i] = b
        prev_p = p_now

    return lac_muscle, lac_blood


def _simulate_batch_sampled_blood_lactate(
    protocol: StepProtocol,
    phys: PhysiologyParams,
    stage_actual_powers: np.ndarray,
    stage_sample_times_s: np.ndarray,
) -> np.ndarray:
    """Vectorized 1-second batch ODE integrator over `n_sim` Monte Carlo draws.

    Parameters
    ----------
    stage_actual_powers : shape (n_sim, n_steps)
    stage_sample_times_s : shape (n_sim, n_steps)

    Returns
    -------
    sampled_lac_blood : shape (n_sim, n_steps)
        Exact linearly interpolated capillary blood lactate at each draw's actual sample times.
    """
    n_sim, n_steps = stage_actual_powers.shape
    step_dur_s = int(round(protocol.step_duration_s))
    pad_tail_s = 35
    total_sim_s = n_steps * step_dur_s + pad_tail_s

    tau_rise = max(5.0, phys.tau_vo2_s - phys.tau_glyc_s)
    tau_settle = phys.z1_settle_tau_s
    tau_z2 = phys.z2_equil_tau_s
    tau_z1_core = 90.0
    decay_a = float(np.exp(-1.0 / tau_rise))
    decay_e = float(np.exp(-1.0 / tau_settle))
    e_transfer = 0.5 * (1.0 + decay_e)
    alpha_z1 = 1.0 - float(np.exp(-1.0 / tau_z1_core))
    alpha_z2 = 1.0 - float(np.exp(-1.0 / tau_z2))
    ceil_span = max(2.0, phys.lac_ceiling_mmol - phys.mlss_ss_lac)

    z1_imp_init = _overshoot_impulse_amplitude(phys.z1_overshoot_mmol * 1.25, tau_rise, tau_settle)
    z1_imp_sub = _overshoot_impulse_amplitude(0.35 * phys.z1_overshoot_mmol * 1.20, tau_rise, tau_settle)
    z2_imp_sub = _overshoot_impulse_amplitude(
        phys.z2_early_transient_mmol * 1.10, tau_rise, min(tau_settle, 120.0)
    )

    # Precompute stage-level target steady states, severe rates, and lag alphas for all (n_sim, n_steps)
    p_all = stage_actual_powers
    is_z1 = p_all <= phys.lt1_true_w
    is_z2 = (p_all > phys.lt1_true_w) & (p_all <= phys.mlss_true_w)
    is_z3 = p_all > phys.mlss_true_w

    ss_all = np.nan_to_num(np.asarray(phys.steady_state_lactate(p_all), dtype=float), nan=phys.mlss_ss_lac)
    sev_rate_all = np.asarray(phys.severe_drift_rate_per_s(p_all), dtype=float)
    alpha_b_all = 1.0 - np.exp(-1.0 / np.asarray(phys.tau_lag(p_all), dtype=float))

    # Prepare integer indices and fractional weights for exact linear interpolation at sample times
    t_clipped = np.clip(stage_sample_times_s, 0.0, float(total_sim_s - 1e-6))
    t_idx0 = np.floor(t_clipped).astype(int)
    t_frac = t_clipped - t_idx0
    sampled_lac_blood = np.zeros((n_sim, n_steps), dtype=float)

    # Initial states at t = 0
    m = np.full(n_sim, phys.resting_lac, dtype=float)
    b = np.full(n_sim, phys.resting_lac, dtype=float)
    a_state = np.where(is_z1[:, 0], z1_imp_init, np.where(is_z2[:, 0], z2_imp_sub, 0.0))
    e_state = np.zeros(n_sim, dtype=float)

    # Store last few seconds around each stage end only when needed; easiest & fast:
    # accumulate into sampled_lac_blood directly whenever t == t_idx0 or t == t_idx0 + 1!
    for t in range(1, total_sim_s + 1):
        stage_idx = min(n_steps - 1, t // step_dur_s)

        # Inject step-onset pulse at exact stage boundaries (t = k * step_dur_s, k = 1..n_steps-1)
        if t < n_steps * step_dur_s and (t % step_dur_s) == 0:
            dp = p_all[:, stage_idx] - p_all[:, stage_idx - 1]
            scale = np.clip(dp / 30.0, 0.5, 1.5)
            inc_mask = dp > 1.0
            a_state = a_state + np.where(
                inc_mask & is_z1[:, stage_idx],
                z1_imp_sub * scale,
                np.where(inc_mask & is_z2[:, stage_idx], z2_imp_sub * scale, 0.0),
            )

        a_next = a_state * decay_a
        e_state = e_state * decay_e + (a_state - a_next) * e_transfer
        a_state = a_next

        z1_col = is_z1[:, stage_idx]
        z2_col = is_z2[:, stage_idx]
        z3_col = is_z3[:, stage_idx]
        ss_col = ss_all[:, stage_idx]

        m_z1 = m + alpha_z1 * (ss_col - m)
        m_z2 = m + alpha_z2 * (ss_col - m)
        m_z3_base = np.where(m < phys.mlss_ss_lac, m + alpha_z2 * (phys.mlss_ss_lac - m), m)
        headroom = np.maximum(0.05, 1.0 - np.maximum(0.0, m_z3_base - phys.mlss_ss_lac) / ceil_span)
        m_z3 = m_z3_base + sev_rate_all[:, stage_idx] * headroom

        m = np.where(z1_col, m_z1, np.where(z2_col, m_z2, m_z3))
        l_mus = np.maximum(0.10, m + e_state)

        b_prev = b
        b = b + alpha_b_all[:, stage_idx] * (l_mus - b)

        # Check if any stage sample time falls inside [t - 1, t]
        # Only stages whose nominal window could overlap t need checking (at most 2 stages)
        for s_chk in (stage_idx - 1, stage_idx):
            if 0 <= s_chk < n_steps:
                hit = t_idx0[:, s_chk] == (t - 1)
                if np.any(hit):
                    sampled_lac_blood[hit, s_chk] = (
                        (1.0 - t_frac[hit, s_chk]) * b_prev[hit] + t_frac[hit, s_chk] * b[hit]
                    )

    return sampled_lac_blood


def simulate_zone_step_responses(
    phys: PhysiologyParams,
    duration_s: float = 600.0,
    powers_w: tuple[float, float, float] | None = None,
) -> dict[DomainName, ZoneStepTrace]:
    """Simulate 0–10 min constant-load responses separately for Zone 1, Zone 2, and Zone 3."""
    n = int(round(duration_s)) + 1
    time_s = np.arange(n, dtype=float)

    if powers_w is None:
        p1 = round(max(100.0, phys.lt1_true_w - 50.0))
        p2 = round(0.5 * (phys.lt1_true_w + phys.mlss_true_w))
        p3 = round(phys.mlss_true_w + 45.0)
    else:
        p1, p2, p3 = powers_w

    configs: list[tuple[DomainName, str, float, float, float]] = [
        (
            "zone1",
            f"Zone 1: Below LT1 ({p1:.0f} W ≤ {phys.lt1_true_w:.0f} W)",
            float(p1),
            float(phys.steady_state_lactate(p1)),
            30.0,
        ),
        (
            "zone2",
            f"Zone 2: Heavy Domain ({p2:.0f} W, LT1–MLSS)",
            float(p2),
            float(phys.lt1_ss_lac),
            30.0,
        ),
        (
            "zone3",
            f"Zone 3: Above MLSS ({p3:.0f} W > {phys.mlss_true_w:.0f} W)",
            float(p3),
            float(phys.mlss_ss_lac),
            30.0,
        ),
    ]

    traces: dict[DomainName, ZoneStepTrace] = {}
    for zone, label, pw, init_lac, dp in configs:
        p_arr = np.full(n, pw, dtype=float)
        l_mus, l_bld = _integrate_compartment_ode(
            p_arr, phys, m0=init_lac, b0=init_lac, initial_step_delta_w=dp, dt=1.0
        )
        ss = float(phys.steady_state_lactate(pw)) if zone != "zone3" else None
        traces[zone] = ZoneStepTrace(
            zone=zone,
            label=label,
            power_w=pw,
            tau_lag_s=float(phys.tau_lag(pw)),
            time_s=time_s,
            lac_muscle=l_mus,
            lac_blood=l_bld,
            lac_ss_target=ss,
        )
    return traces


def simulate_physiological_step_test(
    protocol: StepProtocol,
    phys: PhysiologyParams,
    noise: NoiseModel | None = None,
    apply_device_noise: bool = False,
    timing_bias_s: float = 0.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> PhysiologicalStepTestResult:
    """Simulate a full time-resolved step test at 1-s resolution with domain kinetics & efflux lag."""
    generator = rng if rng is not None else np.random.default_rng(seed)

    stage_target_power = protocol.powers.copy()
    stage_nom_time_s = protocol.stage_end_times_s.copy()
    step_dur_s = int(round(protocol.step_duration_s))
    n_steps = protocol.n_steps
    pad_tail_s = 35
    total_sim_s = n_steps * step_dur_s + pad_tail_s

    if noise is not None:
        stage_power_sd_erg = np.asarray(noise.power_sd(stage_target_power), dtype=float)
        time_sd_val = float(noise.time_sd_s)
    else:
        stage_power_sd_erg = np.full_like(stage_target_power, 1e-6)
        time_sd_val = 0.0

    stage_time_sd_s = np.full_like(stage_nom_time_s, time_sd_val)

    if apply_device_noise and noise is not None and np.any(stage_power_sd_erg > 0):
        stage_actual_power = np.maximum(
            20.0, stage_target_power + generator.normal(0.0, stage_power_sd_erg)
        )
    else:
        stage_actual_power = stage_target_power.copy()

    time_s = np.arange(total_sim_s + 1, dtype=float)
    power_w = np.empty(total_sim_s + 1, dtype=float)
    for idx in range(n_steps):
        t0 = idx * step_dur_s
        t1 = (idx + 1) * step_dur_s
        power_w[t0:t1] = stage_actual_power[idx]
    power_w[n_steps * step_dur_s :] = stage_actual_power[-1]

    lac_muscle, lac_blood = _integrate_compartment_ode(
        power_w,
        phys,
        m0=phys.resting_lac,
        b0=phys.resting_lac,
        initial_step_delta_w=30.0,
        dt=1.0,
    )

    if apply_device_noise and time_sd_val > 0.0:
        dt_jitter = generator.normal(0.0, time_sd_val, size=n_steps)
    else:
        dt_jitter = np.zeros(n_steps, dtype=float)

    stage_start_s = protocol.stage_start_times_s
    stage_sample_time_s = np.clip(
        stage_nom_time_s + timing_bias_s + dt_jitter,
        stage_start_s + 5.0,
        float(total_sim_s),
    )

    stage_lac_blood_at_nom = np.interp(stage_nom_time_s, time_s, lac_blood)
    stage_lac_blood_sampled = np.interp(stage_sample_time_s, time_s, lac_blood)

    if apply_device_noise and noise is not None:
        meter_sd_true = np.asarray(noise.lactate_sd(stage_lac_blood_sampled), dtype=float)
        meter_err = (
            generator.normal(0.0, meter_sd_true) if np.any(meter_sd_true > 0) else np.zeros(n_steps)
        )
        stage_lac_obs = np.maximum(noise.lac_floor, stage_lac_blood_sampled + meter_err)
        stage_lac_sd = np.maximum(1e-4, np.asarray(noise.lactate_sd(stage_lac_obs), dtype=float))
    else:
        stage_lac_obs = stage_lac_blood_sampled.copy()
        if noise is not None:
            stage_lac_sd = np.maximum(1e-4, np.asarray(noise.lactate_sd(stage_lac_obs), dtype=float))
        else:
            stage_lac_sd = np.hypot(0.10, 0.025 * stage_lac_obs)

    power_per_sec = protocol.step_size / protocol.step_duration_s
    stage_power_sd = np.maximum(1e-3, np.hypot(stage_power_sd_erg, stage_time_sd_s * power_per_sec))

    end_idx = n_steps * step_dur_s + 1
    return PhysiologicalStepTestResult(
        protocol=protocol,
        phys=phys,
        time_s=time_s[:end_idx],
        power_w=power_w[:end_idx],
        lac_muscle=lac_muscle[:end_idx],
        lac_blood=lac_blood[:end_idx],
        stage_target_power=stage_target_power,
        stage_actual_power=stage_actual_power,
        stage_nom_time_s=stage_nom_time_s,
        stage_sample_time_s=stage_sample_time_s,
        stage_lac_blood_at_nom=stage_lac_blood_at_nom,
        stage_lac_blood_sampled=stage_lac_blood_sampled,
        stage_lac_obs=stage_lac_obs,
        stage_lac_sd=stage_lac_sd,
        stage_power_sd=stage_power_sd,
        stage_time_sd_s=stage_time_sd_s,
        seed=seed,
    )


def _extract_lt1_lt2(
    data: StepTestData,
    lt1_method: str = "min_plus_0.5",
    split_mode: SplitMode = "auto",
    split_idx: int | None = None,
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
) -> tuple[float, float, bool]:
    """Return (lt1_power, lt2_power, lt2_valid) from a StepTestData instance."""
    lt1_est = detect_lt1(data.power_obs, data.lac_obs, method=lt1_method)
    lt1_w = float(lt1_est.power) if (lt1_est.valid and lt1_est.power is not None) else float("nan")

    try:
        if split_mode == "auto" or split_idx is None:
            fit = find_best_split(
                data.power_obs,
                data.lac_obs,
                data.power_sd,
                data.lac_sd,
                method=method,
                cov_mode=cov_mode,
                interval_mode=interval_mode,
            )
        else:
            fit = fit_piecewise_linear(
                data.power_obs,
                data.lac_obs,
                data.power_sd,
                data.lac_sd,
                split_idx=split_idx,
                method=method,
                cov_mode=cov_mode,
                interval_mode=interval_mode,
            )
        if fit.valid and np.isfinite(fit.x_star):
            return lt1_w, float(fit.x_star), True
    except Exception:
        pass
    return lt1_w, float("nan"), False


def sweep_step_durations(
    base_protocol: StepProtocol,
    phys: PhysiologyParams,
    durations_s: tuple[int, ...] = (60, 120, 180, 240, 300, 360, 480),
    noise: NoiseModel | None = None,
    timing_offset_s: float = 15.0,
    lt1_method: str = "min_plus_0.5",
    method: FitMethod = "odr",
) -> StepDurationSweepResult:
    """Evaluate systematic LT1 & LT2 shifts across step durations (1–8 min) and ±timing offsets."""
    lt1_nom, lt2_nom = [], []
    lt1_early, lt2_early = [], []
    lt1_late, lt2_late = [], []
    sims: dict[int, PhysiologicalStepTestResult] = {}

    for dur_s in durations_s:
        proto = StepProtocol(
            start_power=base_protocol.start_power,
            step_size=base_protocol.step_size,
            n_steps=base_protocol.n_steps,
            step_duration_min=float(dur_s) / 60.0,
        )
        sim_nom = simulate_physiological_step_test(
            proto, phys, noise=noise, apply_device_noise=False, timing_bias_s=0.0
        )
        sim_early = simulate_physiological_step_test(
            proto, phys, noise=noise, apply_device_noise=False, timing_bias_s=-abs(timing_offset_s)
        )
        sim_late = simulate_physiological_step_test(
            proto, phys, noise=noise, apply_device_noise=False, timing_bias_s=+abs(timing_offset_s)
        )
        sims[int(dur_s)] = sim_nom

        l1_n, l2_n, _ = _extract_lt1_lt2(sim_nom.to_step_test_data(), lt1_method=lt1_method, method=method)
        l1_e, l2_e, _ = _extract_lt1_lt2(sim_early.to_step_test_data(), lt1_method=lt1_method, method=method)
        l1_l, l2_l, _ = _extract_lt1_lt2(sim_late.to_step_test_data(), lt1_method=lt1_method, method=method)

        lt1_nom.append(l1_n)
        lt2_nom.append(l2_n)
        lt1_early.append(l1_e)
        lt2_early.append(l2_e)
        lt1_late.append(l1_l)
        lt2_late.append(l2_l)

    return StepDurationSweepResult(
        durations_s=np.asarray(durations_s, dtype=float),
        lt1_powers_nom=np.asarray(lt1_nom, dtype=float),
        lt2_powers_nom=np.asarray(lt2_nom, dtype=float),
        lt2_powers_early=np.asarray(lt2_early, dtype=float),
        lt2_powers_late=np.asarray(lt2_late, dtype=float),
        lt1_powers_early=np.asarray(lt1_early, dtype=float),
        lt1_powers_late=np.asarray(lt1_late, dtype=float),
        timing_offset_s=float(abs(timing_offset_s)),
        lt1_method=lt1_method,
        phys=phys,
        simulations=sims,
    )


def _summarize_mc(
    label: str,
    lt1_list: list[float],
    lt2_list: list[float],
    n_total: int,
    lt1_true_w: float,
    mlss_true_w: float,
) -> CombinedMCSummary:
    a1 = np.asarray(lt1_list, dtype=float)
    a2 = np.asarray(lt2_list, dtype=float)
    n1 = int(len(a1))
    n2 = int(len(a2))

    if n1 > 0:
        m1 = float(np.mean(a1))
        sd1 = float(np.std(a1, ddof=1)) if n1 > 1 else 0.0
        lo1, hi1 = (float(v) for v in np.percentile(a1, [2.5, 97.5]))
        w1 = hi1 - lo1
        b1 = m1 - lt1_true_w
    else:
        m1 = sd1 = lo1 = hi1 = w1 = b1 = float("nan")

    if n2 > 0:
        m2 = float(np.mean(a2))
        sd2 = float(np.std(a2, ddof=1)) if n2 > 1 else 0.0
        lo2, hi2 = (float(v) for v in np.percentile(a2, [2.5, 97.5]))
        w2 = hi2 - lo2
        b2 = m2 - mlss_true_w
        rmse2 = float(np.sqrt(np.mean((a2 - mlss_true_w) ** 2)))
    else:
        m2 = sd2 = lo2 = hi2 = w2 = b2 = rmse2 = float("nan")

    return CombinedMCSummary(
        label=label,
        lt1_samples=a1,
        lt2_samples=a2,
        n_total=n_total,
        n_valid_lt1=n1,
        n_valid_lt2=n2,
        n_degenerate_lt2=n_total - n2,
        lt1_mean=m1,
        lt1_sd=sd1,
        lt1_ci95=(lo1, hi1),
        lt1_width95=w1,
        lt1_bias=b1,
        lt2_mean=m2,
        lt2_sd=sd2,
        lt2_ci95=(lo2, hi2),
        lt2_width95=w2,
        lt2_bias=b2,
        lt2_rmse=rmse2,
    )


def run_combined_test_mc(
    protocol: StepProtocol,
    phys: PhysiologyParams,
    noise: NoiseModel,
    n_sim: int = 500,
    split_mode: SplitMode = "auto",
    lt1_method: str = "min_plus_0.5",
    method: FitMethod = "odr",
    cov_mode: CovMode = "lack_of_fit",
    interval_mode: IntervalMode = "95ci",
    seed: int | None = 42,
) -> CombinedTestMCResult:
    """Side-by-side purely test-related Monte Carlo comparing Part A only vs. Part A + Part B."""
    if n_sim < 1:
        raise ValueError("n_sim must be >= 1.")

    rng_a = np.random.default_rng(seed)
    rng_ab = np.random.default_rng(None if seed is None else seed + 10_000)

    powers = protocol.powers
    n_steps = protocol.n_steps
    nom_times_s = protocol.stage_end_times_s
    stage_starts = protocol.stage_start_times_s
    power_per_sec = protocol.step_size / protocol.step_duration_s
    p_sd_erg = np.asarray(noise.power_sd(powers), dtype=float)
    t_sd_arr = np.full_like(nom_times_s, float(noise.time_sd_s))
    p_sd_eff = np.maximum(1e-3, np.hypot(p_sd_erg, t_sd_arr * power_per_sec))

    fixed_split_a: int | None = None
    fixed_split_ab: int | None = None
    if split_mode == "fixed":
        l_stat_0 = np.asarray(phys.static_reference_lactate(powers), dtype=float)
        sy_stat_0 = np.maximum(1e-4, np.asarray(noise.lactate_sd(l_stat_0), dtype=float))
        fixed_split_a = find_best_split(
            powers, l_stat_0, p_sd_eff, sy_stat_0, method=method, cov_mode=cov_mode, interval_mode=interval_mode
        ).split_idx
        sim_ab_0 = simulate_physiological_step_test(
            protocol, phys, noise=noise, apply_device_noise=False
        ).to_step_test_data()
        fixed_split_ab = find_best_split(
            sim_ab_0.power_obs,
            sim_ab_0.lac_obs,
            sim_ab_0.power_sd,
            sim_ab_0.lac_sd,
            method=method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
        ).split_idx

    # --- Track 1: Part A Only (Static idealized curve + device/sampling errors) ---
    lt1_a: list[float] = []
    lt2_a: list[float] = []
    for _ in range(n_sim):
        p_act = np.maximum(20.0, powers + (rng_a.normal(0.0, p_sd_erg) if np.any(p_sd_erg > 0) else 0.0))
        l_true_act = np.asarray(phys.static_reference_lactate(p_act), dtype=float)
        l_sd_true = np.asarray(noise.lactate_sd(l_true_act), dtype=float)
        l_obs = np.maximum(
            noise.lac_floor, l_true_act + (rng_a.normal(0.0, l_sd_true) if np.any(l_sd_true > 0) else 0.0)
        )
        dt_jit = (
            rng_a.normal(0.0, noise.time_sd_s, size=n_steps) if noise.time_sd_s > 0.0 else np.zeros(n_steps)
        )
        p_obs = np.maximum(1.0, powers + dt_jit * power_per_sec)
        l_sd_obs = np.maximum(1e-4, np.asarray(noise.lactate_sd(l_obs), dtype=float))

        step_data = StepTestData(
            power_target=powers,
            power_obs=p_obs,
            power_sd=p_sd_eff,
            lac_true=l_true_act,
            lac_obs=l_obs,
            lac_sd=l_sd_obs,
            power_sd_true=p_sd_eff,
            lac_sd_true=l_sd_true,
            time_target_s=nom_times_s,
            time_obs_s=np.maximum(1.0, nom_times_s + dt_jit),
            time_sd_s=t_sd_arr,
            power_actual=p_act,
            step_duration_s=protocol.step_duration_s,
        )
        l1, l2, ok2 = _extract_lt1_lt2(
            step_data,
            lt1_method=lt1_method,
            split_mode=split_mode,
            split_idx=fixed_split_a,
            method=method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
        )
        if np.isfinite(l1):
            lt1_a.append(l1)
        if ok2 and np.isfinite(l2):
            lt2_a.append(l2)

    # --- Track 2: Part A + Part B (Vectorized 1-s ODE batch + Device/Sampling errors) ---
    if np.any(p_sd_erg > 0):
        p_act_batch = np.maximum(20.0, powers[None, :] + rng_ab.normal(0.0, p_sd_erg[None, :], size=(n_sim, n_steps)))
    else:
        p_act_batch = np.broadcast_to(powers[None, :], (n_sim, n_steps)).copy()

    if noise.time_sd_s > 0.0:
        dt_jit_batch = rng_ab.normal(0.0, noise.time_sd_s, size=(n_sim, n_steps))
    else:
        dt_jit_batch = np.zeros((n_sim, n_steps), dtype=float)

    total_sim_s = n_steps * int(round(protocol.step_duration_s)) + 35
    t_samp_batch = np.clip(
        nom_times_s[None, :] + dt_jit_batch,
        stage_starts[None, :] + 5.0,
        float(total_sim_s),
    )

    lac_blood_batch = _simulate_batch_sampled_blood_lactate(protocol, phys, p_act_batch, t_samp_batch)
    lac_sd_true_batch = np.asarray(noise.lactate_sd(lac_blood_batch), dtype=float)
    if np.any(lac_sd_true_batch > 0):
        lac_obs_batch = np.maximum(noise.lac_floor, lac_blood_batch + rng_ab.normal(0.0, lac_sd_true_batch))
    else:
        lac_obs_batch = np.maximum(noise.lac_floor, lac_blood_batch)
    lac_sd_obs_batch = np.maximum(1e-4, np.asarray(noise.lactate_sd(lac_obs_batch), dtype=float))

    lt1_ab: list[float] = []
    lt2_ab: list[float] = []
    for i in range(n_sim):
        step_data_ab = StepTestData(
            power_target=powers,
            power_obs=powers,
            power_sd=p_sd_eff,
            lac_true=lac_blood_batch[i],
            lac_obs=lac_obs_batch[i],
            lac_sd=lac_sd_obs_batch[i],
            power_sd_true=p_sd_eff,
            lac_sd_true=lac_sd_true_batch[i],
            time_target_s=nom_times_s,
            time_obs_s=t_samp_batch[i],
            time_sd_s=t_sd_arr,
            power_actual=p_act_batch[i],
            step_duration_s=protocol.step_duration_s,
        )
        l1, l2, ok2 = _extract_lt1_lt2(
            step_data_ab,
            lt1_method=lt1_method,
            split_mode=split_mode,
            split_idx=fixed_split_ab,
            method=method,
            cov_mode=cov_mode,
            interval_mode=interval_mode,
        )
        if np.isfinite(l1):
            lt1_ab.append(l1)
        if ok2 and np.isfinite(l2):
            lt2_ab.append(l2)

    sum_a = _summarize_mc(
        "Part A Only (Pure Method + Device Statistics)",
        lt1_a,
        lt2_a,
        n_sim,
        phys.lt1_true_w,
        phys.mlss_true_w,
    )
    sum_ab = _summarize_mc(
        "Part A + Part B (Full Test-Related Uncertainty)",
        lt1_ab,
        lt2_ab,
        n_sim,
        phys.lt1_true_w,
        phys.mlss_true_w,
    )

    return CombinedTestMCResult(
        protocol=protocol,
        phys=phys,
        noise=noise,
        part_a=sum_a,
        part_ab=sum_ab,
        lt1_method=lt1_method,
        split_mode=split_mode,
        n_sim=n_sim,
        seed=seed,
    )
