"""Generate publication-grade Module 2 (Spiroergometry) slide figures into figures/spiro/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.plotting import save_figure
from core.plotting_spiro import (
    plot_spiro_clean_mpl,
    plot_spiro_disturbances_mpl,
    plot_spiro_fatmax_bias_mpl,
    plot_spiro_fatmax_mpl,
    plot_spiro_smoothing_lab_mpl,
    plot_spiro_vt1_report_mpl,
    plot_spiro_vt2_report_mpl,
    plot_spiro_vt_mc_mpl,
)
from core.spiro_generator import (
    SPIRO_NOISE_PRESETS,
    SpiroAthleteProfile,
    SpiroNoiseModel,
    SpiroStepProtocol,
    simulate_spiro_test,
)
from core.spiro_smoothing import apply_spiro_smoothing
from core.spiro_thresholds import (
    detect_fatmax_all,
    detect_vt1_vslope,
    detect_vt2_ve_vco2,
    monte_carlo_spiro,
)


def generate_spiro_figures(output_dir: Path | None = None, seed: int = 42) -> list[Path]:
    out_dir = output_dir if output_dir is not None else ROOT / "figures" / "spiro"
    generated: list[Path] = []

    protocol = SpiroStepProtocol(
        start_power_w=110.0,
        step_increment_w=30.0,
        step_duration_s=180.0,
        max_power_w=440.0,
        rest_baseline_s=60.0,
    )
    athlete = SpiroAthleteProfile(
        vt1_true_w=240.0,
        vt2_true_w=330.0,
        baseline_rer=0.86,
        sharpness=0.35,
        tau_kin_s=35.0,
    )
    noise = SPIRO_NOISE_PRESETS["Typical Lab CPET (Erratic Drift + Light Leaks)"]

    data = simulate_spiro_test(protocol=protocol, athlete=athlete, noise=noise, seed=seed)

    # Fig 1: Clean multi-channel physiology (60 s rest + organic kinetics + slow component)
    fig1 = plot_spiro_clean_mpl(data)
    generated.extend(save_figure(fig1, out_dir, "fig1_spiro_clean_physiology", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig1)

    # Fig 2: Clean vs. calibrated erratic non-periodic disturbances
    fig2 = plot_spiro_disturbances_mpl(data, show_true=True)
    generated.extend(save_figure(fig2, out_dir, "fig2_spiro_erratic_disturbances", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig2)

    # Fig 3: Smoothing-window comparison (lag + autocorrelation + surviving drift)
    sm10 = apply_spiro_smoothing(data, method="trailing_ma", window_s=10.0)
    sm30_tr = apply_spiro_smoothing(data, method="trailing_ma", window_s=30.0)
    sm30_ct = apply_spiro_smoothing(data, method="centered_ma", window_s=30.0)
    fig3 = plot_spiro_smoothing_lab_mpl(data, [sm10, sm30_tr, sm30_ct], signal_key="vo2")
    generated.extend(save_figure(fig3, out_dir, "fig3_spiro_smoothing_comparison", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig3)

    # Fig 4a & 4b: Cortex MetaMax-style VT1 (Page 13/14) & VT2 (Page 15) Report Views
    vt1 = detect_vt1_vslope(sm30_tr)
    vt2 = detect_vt2_ve_vco2(sm30_tr, vt1_result=vt1)
    fig4a = plot_spiro_vt1_report_mpl(data, sm30_tr, vt1, show_true=True)
    generated.extend(save_figure(fig4a, out_dir, "fig4a_spiro_vt1_report", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig4a)

    fig4b = plot_spiro_vt2_report_mpl(data, sm30_tr, vt2, show_true=True)
    generated.extend(save_figure(fig4b, out_dir, "fig4b_spiro_vt2_report", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig4b)

    # Fig 4: VT1 & VT2 Monte Carlo spread
    mc = monte_carlo_spiro(
        protocol=protocol, athlete=athlete, noise=noise,
        smoothing_method="trailing_ma", window_s=30.0, poly_order=3,
        n_sim=200, seed=seed,
    )
    fig4 = plot_spiro_vt_mc_mpl(mc)
    generated.extend(save_figure(fig4, out_dir, "fig4_spiro_vt_monte_carlo", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig4)

    # Fig 5: FATmax curve-method comparison + Monte Carlo spread
    fatmax = detect_fatmax_all(data, sm30_tr, poly_order=3)
    fig5 = plot_spiro_fatmax_mpl(data, sm30_tr, fatmax, mc=mc)
    generated.extend(save_figure(fig5, out_dir, "fig5_spiro_fatmax_methods", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig5)

    # Fig 6: ±2% CO2 gas calibration bias impact on FATmax
    bias_runs = {}
    for b_pct in (-2.0, 0.0, +2.0):
        nm_b = SpiroNoiseModel(
            sigma_bbb_shared=noise.sigma_bbb_shared,
            sigma_bbb_gas=noise.sigma_bbb_gas,
            drift_amp=noise.drift_amp,
            drift_gas_amp=noise.drift_gas_amp,
            leak_rate_per_min=noise.leak_rate_per_min,
            co2_bias_pct=b_pct,
            channel_lag_s=0.0,
            sigma_pet_mmhg=noise.sigma_pet_mmhg,
        )
        d_b = simulate_spiro_test(protocol=protocol, athlete=athlete, noise=nm_b, seed=seed)
        sm_b = apply_spiro_smoothing(d_b, method="trailing_ma", window_s=30.0)
        fm_b = detect_fatmax_all(d_b, sm_b, poly_order=3)
        bias_runs[b_pct] = (d_b, sm_b, fm_b)

    fig6 = plot_spiro_fatmax_bias_mpl(
        bias_runs[-2.0][0], bias_runs[0.0][0], bias_runs[+2.0][0],
        bias_runs[-2.0][1], bias_runs[0.0][1], bias_runs[+2.0][1],
        bias_runs[-2.0][2], bias_runs[0.0][2], bias_runs[+2.0][2],
    )
    generated.extend(save_figure(fig6, out_dir, "fig6_spiro_fatmax_co2_bias", formats=("pdf", "png"), dpi=300).values())
    plt.close(fig6)

    return generated


if __name__ == "__main__":
    files = generate_spiro_figures()
    print(f"Generated {len(files)} Spiroergometry figure files:")
    for p in files:
        print(f"  - {p.relative_to(ROOT)}")
