"""Generate publication-grade Module 1 (Lactate) slide figures into figures/lactate/."""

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
    sweep_all_splits,
)
from core.generator import (
    ATHLETE_PRESETS,
    NOISE_PRESETS,
    PROTOCOL_PRESETS,
    StepProtocol,
    simulate_step_test,
)
from core.lt1 import detect_all_lt1, run_lt1_monte_carlo
from core.plotting import (
    plot_interval_comparison_mpl,
    plot_lt1_combined_mpl,
    plot_lt2_monte_carlo_mpl,
    plot_piecewise_fit_mpl,
    plot_protocol_comparison_mpl,
    plot_split_sensitivity_mpl,
    plot_step_test_mpl,
    save_figure,
)


def generate_lactate_figures(output_dir: Path | None = None, seed: int = 42) -> list[Path]:
    out_dir = output_dir if output_dir is not None else ROOT / "figures" / "lactate"
    generated: list[Path] = []

    athlete = ATHLETE_PRESETS["Trained Amateur"]
    protocol = PROTOCOL_PRESETS["Trained Amateur"]
    noise = NOISE_PRESETS["Standard Field / Handheld Analyzer"]

    data = simulate_step_test(athlete, protocol, noise, seed=seed)
    ghosts = [simulate_step_test(athlete, protocol, noise, seed=seed + 1000 + i) for i in range(6)]

    # Fig 1: Stage 1 — Smooth reality vs noisy step test
    fig1 = plot_step_test_mpl(data, athlete, protocol, show_true_curve=True, show_error_bars=True, ghost_runs=ghosts)
    generated.extend(save_figure(fig1, out_dir, "fig1_step_test_reality", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig1)

    # Fig 2: Stage 2 — LT1 fragility & Monte Carlo instability
    lt1_ests = detect_all_lt1(data.power_obs, data.lac_obs)
    lt1_mc = run_lt1_monte_carlo(athlete, protocol, noise, n_sim=500, seed=seed)
    fig2 = plot_lt1_combined_mpl(data, athlete, protocol, lt1_ests, lt1_mc)
    generated.extend(save_figure(fig2, out_dir, "fig2_lt1_instability", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig2)

    # Fig 3: Stage 3 — Piecewise linear LT2 with full-covariance 95% CI
    best_fit = find_best_split(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    fig3 = plot_piecewise_fit_mpl(data, best_fit, athlete=athlete, show_true_curve=True)
    generated.extend(save_figure(fig3, out_dir, "fig3_lt2_piecewise_ci", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig3)

    # Fig 4: Stage 4 — Split / cut-point sensitivity
    all_splits = sweep_all_splits(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    fig4 = plot_split_sensitivity_mpl(all_splits, best_fit.split_idx, data.power_obs)
    generated.extend(save_figure(fig4, out_dir, "fig4_split_sensitivity", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig4)

    # Fig 5: Stage 5 — Monte Carlo reality check (Fixed split vs Auto-Cut)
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
    fig5 = plot_lt2_monte_carlo_mpl(mc_fixed, mc_auto=mc_auto, single_fit=best_fit)
    generated.extend(save_figure(fig5, out_dir, "fig5_lt2_monte_carlo", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig5)

    # Fig 6: Statistical assumption comparison (1sigma vs 95% meas vs 95% lack-of-fit)
    f_1s = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=best_fit.split_idx, method="odr", cov_mode="measurement", interval_mode="1sigma",
    )
    f_95m = fit_piecewise_linear(
        data.power_obs, data.lac_obs, data.power_sd, data.lac_sd,
        split_idx=best_fit.split_idx, method="odr", cov_mode="measurement", interval_mode="95ci",
    )
    fig6 = plot_interval_comparison_mpl(data, f_1s, f_95m, best_fit, athlete=athlete)
    generated.extend(save_figure(fig6, out_dir, "fig6_assumption_comparison", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig6)

    # Fig 7: Protocol comparison (1-min / 20 W vs 3-min / 30 W)
    proto_20w = StepProtocol(start_power=100.0, step_size=20.0, n_steps=14, step_duration_min=1.0)
    proto_30w = StepProtocol(start_power=100.0, step_size=30.0, n_steps=10, step_duration_min=3.0)
    data_20w = simulate_step_test(athlete, proto_20w, noise, seed=seed)
    fit_20w = find_best_split(
        data_20w.power_obs, data_20w.lac_obs, data_20w.power_sd, data_20w.lac_sd,
        method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    mc_20w = run_lt2_monte_carlo(
        athlete, proto_20w, noise, n_sim=300, seed=seed,
        split_mode="auto", method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    mc_30w = run_lt2_monte_carlo(
        athlete, proto_30w, noise, n_sim=300, seed=seed,
        split_mode="auto", method="odr", cov_mode="lack_of_fit", interval_mode="95ci",
    )
    fig7 = plot_protocol_comparison_mpl(
        data_20w, fit_20w, mc_20w, "1-min / 20 W",
        data, best_fit, mc_30w, "3-min / 30 W",
        athlete=athlete,
    )
    generated.extend(
        save_figure(fig7, out_dir, "fig7_protocol_comparison_20w_vs_30w", formats=("pdf", "png"), dpi=300).values()
    )
    plt.close(fig7)

    return generated


if __name__ == "__main__":
    files = generate_lactate_figures()
    print(f"Generated {len(files)} Lactate figure files:")
    for p in files:
        print(f"  - {p.relative_to(ROOT)}")
