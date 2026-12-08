"""Unit & physiological invariant tests for Module 1 Part B (core/lactate_physiology.py)."""

from __future__ import annotations

import numpy as np
import pytest

from core.generator import NoiseModel, StepProtocol
from core.lactate_physiology import (
    PhysiologyParams,
    _simulate_batch_sampled_blood_lactate,
    run_combined_test_mc,
    simulate_physiological_step_test,
    simulate_zone_step_responses,
    sweep_step_durations,
)


def test_physiology_params_tau_lag_and_steady_state() -> None:
    phys = PhysiologyParams()

    # Established intensity-dependent efflux lag increases monotonically across intensity domains
    t_low = phys.tau_lag(140.0)
    t_lt1 = phys.tau_lag(phys.lt1_true_w)
    t_mlss = phys.tau_lag(phys.mlss_true_w)
    t_sev = phys.tau_lag(440.0)
    assert 39.0 < t_low < t_lt1 < t_mlss < t_sev < 131.0
    assert t_mlss == pytest.approx(phys.tau_lag_base_s + 0.5 * phys.delta_tau_efflux_s)

    # Steady-state exists for P <= MLSS and is NaN above MLSS
    assert np.isfinite(phys.steady_state_lactate(180.0))
    assert np.isfinite(phys.steady_state_lactate(phys.mlss_true_w))
    assert np.isnan(phys.steady_state_lactate(phys.mlss_true_w + 10.0))
    assert phys.steady_state_lactate(phys.lt1_true_w) == pytest.approx(phys.lt1_ss_lac)
    assert phys.steady_state_lactate(phys.mlss_true_w) == pytest.approx(phys.mlss_ss_lac)

    with pytest.raises(ValueError):
        PhysiologyParams(lt1_true_w=330.0, mlss_true_w=320.0)


def test_zone_step_responses_match_physiological_domains() -> None:
    phys = PhysiologyParams()
    traces = simulate_zone_step_responses(phys, duration_s=600.0)
    z1, z2, z3 = traces["zone1"], traces["zone2"], traces["zone3"]

    # Zone 1 (< LT1): early-lactate transient overshoot peaking ~1-3 min, then settling downward
    peak_z1 = float(np.max(z1.lac_blood[45:210]))
    assert peak_z1 > z1.lac_blood[0] + 0.15
    assert z1.lac_blood[600] < peak_z1 - 0.10
    assert abs(z1.lac_blood[600] - float(z1.lac_ss_target)) < 0.08

    # Zone 2 (LT1 - MLSS): slow monotonic rise toward steady state, unfinished at 1-3 min
    assert z2.lac_blood[60] < z2.lac_blood[180] < z2.lac_blood[360] < z2.lac_blood[600]
    assert z2.lac_blood[180] < float(z2.lac_ss_target) - 0.10

    # Zone 3 (> MLSS): no steady state — continuous rise + muscle leads blood (efflux lag)
    assert z3.lac_ss_target is None
    assert z3.lac_blood[60] < z3.lac_blood[180] < z3.lac_blood[360] < z3.lac_blood[600]
    assert z3.lac_blood[600] > z3.lac_blood[180] + 2.5
    assert np.all(z3.lac_muscle[30:] > z3.lac_blood[30:])


def test_vectorized_batch_ode_matches_scalar_integrator() -> None:
    phys = PhysiologyParams()
    protocol = StepProtocol.from_power_range(110.0, 440.0, 30.0, 180.0)
    noise = NoiseModel.from_device_spec(0.15, 0.035, 2.0, 8.0)

    sims = [
        simulate_physiological_step_test(protocol, phys, noise=noise, apply_device_noise=True, seed=100 + i)
        for i in range(4)
    ]
    p_batch = np.vstack([s.stage_actual_power for s in sims])
    t_batch = np.vstack([s.stage_sample_time_s for s in sims])

    batch_lac = _simulate_batch_sampled_blood_lactate(protocol, phys, p_batch, t_batch)
    scalar_lac = np.vstack([s.stage_lac_blood_sampled for s in sims])

    assert np.allclose(batch_lac, scalar_lac, rtol=1e-6, atol=1e-6)


def test_step_duration_sweep_and_timing_interaction() -> None:
    phys = PhysiologyParams()
    protocol = StepProtocol.from_power_range(110.0, 440.0, 30.0, 180.0)
    noise = NoiseModel.from_device_spec(0.15, 0.035, 2.0, 5.0)

    sweep = sweep_step_durations(protocol, phys, noise=noise, timing_offset_s=15.0)
    assert len(sweep.durations_s) == 7
    # Short 1-min step duration systematically overestimates LT2 compared to 6-min & 8-min steps
    assert sweep.lt2_powers_nom[0] > sweep.lt2_powers_nom[-2] + 15.0
    assert sweep.lt2_powers_nom[0] > phys.mlss_true_w + 15.0

    # Above MLSS, sampling 15 s late reads measurably higher capillary blood lactate
    sim_nom = simulate_physiological_step_test(protocol, phys, apply_device_noise=False, timing_bias_s=0.0)
    sim_late = simulate_physiological_step_test(protocol, phys, apply_device_noise=False, timing_bias_s=15.0)
    sev_mask = protocol.powers > phys.mlss_true_w
    assert np.all(sim_late.stage_lac_obs[sev_mask] > sim_nom.stage_lac_obs[sev_mask] + 0.05)


def test_combined_test_mc_reproducibility_and_bias_decomposition() -> None:
    phys = PhysiologyParams()
    # 1-min protocol exposes dramatic systematic protocol bias in Part A + Part B vs Part A Only
    proto_1m = StepProtocol.from_power_range(110.0, 440.0, 30.0, 60.0)
    noise = NoiseModel.from_device_spec(0.15, 0.035, 2.0, 5.0)

    mc1 = run_combined_test_mc(proto_1m, phys, noise, n_sim=60, split_mode="auto", seed=42)
    mc2 = run_combined_test_mc(proto_1m, phys, noise, n_sim=60, split_mode="auto", seed=42)

    assert np.array_equal(mc1.part_a.lt2_samples, mc2.part_a.lt2_samples)
    assert np.array_equal(mc1.part_ab.lt2_samples, mc2.part_ab.lt2_samples)
    assert mc1.part_a.n_valid_lt2 + mc1.part_a.n_degenerate_lt2 == 60
    assert mc1.part_ab.n_valid_lt2 + mc1.part_ab.n_degenerate_lt2 == 60

    # Part A Only stays near True MLSS; Part A + Part B shifts systematically upward on 1-min steps
    assert abs(mc1.part_a.lt2_bias) < 12.0
    assert mc1.part_ab.lt2_bias > mc1.part_a.lt2_bias + 15.0
    assert mc1.part_ab.lt2_rmse > mc1.part_a.lt2_rmse
