"""Generate publication-grade Module 1 (Lactate Part A & Part B) slide figures into figures/lactate/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.fitting import (
    find_best_split,
    fit_piecewise_linear,
    run_lt2_monte_carlo,
)
from core.generator import (
    ATHLETE_PRESETS,
    NoiseModel,
    StepProtocol,
    simulate_step_test,
)
from core.lactate_physiology import (
    PhysiologyParams,
    run_combined_test_mc,
    simulate_physiological_step_test,
    simulate_zone_step_responses,
    sweep_step_durations,
)
from core.lt1 import detect_all_lt1, run_lt1_monte_carlo
from core.plotting import (
    plot_combined_test_mc_mpl,
    plot_interval_comparison_mpl,
    plot_lt1_combined_mpl,
    plot_lt2_monte_carlo_mpl,
    plot_piecewise_time_mpl,
    plot_step_duration_shift_mpl,
    plot_step_test_time_mpl,
    plot_zone_kinetics_mpl,
    save_figure,
)


def generate_lactate_figures(output_dir: Path | None = None, seed: int = 42) -> list[Path]:
    out_dir = output_dir if output_dir is not None else ROOT / "figures" / "lactate"
    generated: list[Path] = []

    athlete = ATHLETE_PRESETS["Competitive Cyclist (MLSS ~320 W)"]
    protocol = StepProtocol.from_power_range(110.0, 440.0, 30.0, 180.0)
    noise = NoiseModel.from_device_spec(
        lac_abs_sd=0.15, lac_rel_cv=0.035, ergometer_error_pct=2.0, time_sd_s=5.0
    )

    data = simulate_step_test(athlete, protocol, noise, seed=seed)
    ghosts = [simulate_step_test(athlete, protocol, noise, seed=seed + 1000 + i) for i in range(5)]

    # --- PART A FIGURES (Time + Synced Power Staircase) ---

    # Fig A1/A2: Time + Power step test with device/sampling uncertainty & repeats
    fig_a1 = plot_step_test_time_mpl(
        data, athlete, protocol, show_true_curve=True, show_error_bars=True, ghost_runs=ghosts
    )
    generated.extend(save_figure(fig_a1, out_dir, "fig_a1_step_test_time_device", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_a1)

    # Fig A3: LT1 fragility & noise floor Monte Carlo
    lt1_methods = ("baseline_plus_0.5", "min_plus_0.5", "fixed_2.0")
    lt1_ests = detect_all_lt1(data.power_obs, data.lac_obs, methods=lt1_methods)
    lt1_mc = run_lt1_monte_carlo(athlete, protocol, noise, methods=lt1_methods, n_sim=500, seed=seed)
    fig_a3 = plot_lt1_combined_mpl(data, athlete, protocol, lt1_ests, lt1_mc)
    generated.extend(save_figure(fig_a3, out_dir, "fig_a3_lt1_noise_floor", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_a3)

    # Fig A4: Piecewise linear LT2 on Time + Power axis with full-covariance 95% CI
    best_fit = find_best_split(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    fig_a4 = plot_piecewise_time_mpl(data, best_fit, protocol, athlete=athlete, show_true_curve=True)
    generated.extend(save_figure(fig_a4, out_dir, "fig_a4_piecewise_time_ci", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_a4)

    # Fig A5a: Pure statistical & device LT2 Monte Carlo (Fixed vs Auto-Cut)
    mc_fixed = run_lt2_monte_carlo(
        athlete, protocol, noise, n_sim=400, seed=seed,
        split_mode="fixed", split_idx=best_fit.split_idx,
        method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    mc_auto = run_lt2_monte_carlo(
        athlete, protocol, noise, n_sim=400, seed=seed,
        split_mode="auto", split_idx=None,
        method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    fig_a5 = plot_lt2_monte_carlo_mpl(mc_fixed, mc_auto=mc_auto, single_fit=best_fit)
    generated.extend(save_figure(fig_a5, out_dir, "fig_a5_pure_stat_lt2_mc", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_a5)

    # Fig A5b: Statistical assumption comparison (1sigma vs 95% meas vs 95% lack-of-fit)
    f_1s = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=best_fit.split_idx, method="odr", cov_mode="measurement", interval_mode="1sigma",
    )
    f_95m = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=best_fit.split_idx, method="odr", cov_mode="measurement", interval_mode="95ci",
    )
    fig_a5b = plot_interval_comparison_mpl(data, f_1s, f_95m, best_fit, athlete=athlete)
    generated.extend(save_figure(fig_a5b, out_dir, "fig_a5_assumption_comparison", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_a5b)

    # --- PART B FIGURES (Physiological Domain Kinetics, Duration Shift & Combined MC) ---

    phys = PhysiologyParams()

    # Fig B1: 3-panel Zone 1 (<LT1), Zone 2 (Heavy), Zone 3 (>MLSS) within-step traces
    zone_traces = simulate_zone_step_responses(phys, duration_s=600.0)
    fig_b1 = plot_zone_kinetics_mpl(zone_traces, step_duration_s=180.0, time_sd_s=10.0, show_muscle=True)
    generated.extend(save_figure(fig_b1, out_dir, "fig_b1_zone_kinetics", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_b1)

    # Fig B2: Step-duration shift (1–8 min) vs. true MLSS & LT1
    sim_3m = simulate_physiological_step_test(protocol, phys, noise=noise, apply_device_noise=False)
    sweep = sweep_step_durations(protocol, phys, noise=noise, timing_offset_s=15.0)
    fig_b2 = plot_step_duration_shift_mpl(sim_3m, sweep)
    generated.extend(save_figure(fig_b2, out_dir, "fig_b2_step_duration_shift", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_b2)

    # Fig B3: Side-by-side Monte Carlo (Part A Only vs. Part A + Part B) on 1-min and 3-min steps
    proto_1m = StepProtocol.from_power_range(110.0, 440.0, 30.0, 60.0)
    comb_mc = run_combined_test_mc(proto_1m, phys, noise, n_sim=400, split_mode="auto", seed=seed)
    fig_b3 = plot_combined_test_mc_mpl(comb_mc)
    generated.extend(save_figure(fig_b3, out_dir, "fig_b3_combined_test_mc", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig_b3)

    return generated


if __name__ == "__main__":
    files = generate_lactate_figures()
    print(f"Generated {len(files)} Lactate figure files:")
    for p in files:
        print(f"  - {p.relative_to(ROOT)}")
