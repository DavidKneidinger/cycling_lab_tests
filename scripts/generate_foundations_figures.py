"""Generate publication-grade Module 0 (Foundations) slide figures into figures/foundations/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.foundations import (
    repeat_mean_experiments,
    simulate_exponential_window_fit,
    simulate_linear_fit,
    simulate_repeated_line_fits,
)
from core.plotting_foundations import (
    plot_exponential_curvature_mpl,
    plot_mean_caterpillar_mpl,
    plot_sample_size_comparison_mpl,
)
from core.theme import save_figure


def generate_foundations_figures(output_dir: Path | None = None, seed: int = 42) -> list[Path]:
    out_dir = output_dir if output_dir is not None else ROOT / "figures" / "foundations"
    generated: list[Path] = []

    # 1. Tab 1 — N=4 vs N=25 Linear Fit Comparison
    fit4 = simulate_linear_fit(n=4, m_true=0.5, b_true=1.0, sigma=0.5, seed=seed)
    rep4 = simulate_repeated_line_fits(n=4, n_repeats=40, m_true=0.5, b_true=1.0, sigma=0.5, seed=seed + 100)
    fit25 = simulate_linear_fit(n=25, m_true=0.5, b_true=1.0, sigma=0.5, seed=seed)
    rep25 = simulate_repeated_line_fits(n=25, n_repeats=40, m_true=0.5, b_true=1.0, sigma=0.5, seed=seed + 100)
    fig1 = plot_sample_size_comparison_mpl(fit4, rep4, fit25, rep25)
    saved1 = save_figure(fig1, out_dir, "fig1_linear_fit_n4_vs_n25", formats=("pdf", "png"), dpi=300)
    plt.close(fig1)
    generated.extend(saved1.values())

    # 2. Tab 2 — CI Caterpillar Plot
    cat = repeat_mean_experiments(mu_true=2.0, sigma=0.20, n=4, n_repeats=50, conf_level=0.95, seed=seed)
    fig2 = plot_mean_caterpillar_mpl(cat)
    saved2 = save_figure(fig2, out_dir, "fig2_ci_caterpillar", formats=("pdf", "png"), dpi=300)
    plt.close(fig2)
    generated.extend(saved2.values())

    # 3. Tab 3 — Extrapolation & Steep Exponential Curvature (Bridge to LT2)
    res_early = simulate_exponential_window_fit(
        n_total=11, exp_amplitude=0.35, sigma=0.25, fit_x_min=1.0, fit_x_max=6.0, seed=seed
    )
    res_late = simulate_exponential_window_fit(
        n_total=11, exp_amplitude=0.35, sigma=0.25, fit_x_min=4.0, fit_x_max=9.0, seed=seed
    )
    fig3 = plot_exponential_curvature_mpl(res_early, res_late, extrap_span=2.0)
    saved3 = save_figure(fig3, out_dir, "fig3_extrapolation_exponential_curvature", formats=("pdf", "png"), dpi=300)
    plt.close(fig3)
    generated.extend(saved3.values())

    return generated


if __name__ == "__main__":
    files = generate_foundations_figures()
    print(f"Generated {len(files)} Foundations figure files:")
    for p in files:
        print(f"  - {p.relative_to(ROOT)}")
