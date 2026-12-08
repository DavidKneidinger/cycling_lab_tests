"""UI, module-import, palette-audit, and plotting smoke tests.

Guarantees that:
1. Every PALETTE[...] lookup across core/, views/, scripts/, and app.py resolves cleanly.
2. Every module in core/ and views/ imports without runtime errors.
3. Every Plotly and Matplotlib plotting function in core/ renders with default data
   without KeyError or runtime errors.
4. Streamlit AppTest renders app.py and all 4 pages in views/ (home, foundations,
   lactate, spiro) with zero exceptions.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pytest
from matplotlib.figure import Figure
from streamlit.testing.v1 import AppTest

from core import plotting as cp
from core import plotting_foundations as cpf
from core import plotting_spiro as cps
from core.fitting import (
    find_best_split,
    fit_piecewise_linear,
    run_lt2_monte_carlo,
    sweep_all_splits,
)
from core.foundations import (
    repeat_mean_experiments,
    simulate_exponential_window_fit,
    simulate_linear_fit,
    simulate_mean_experiment,
    simulate_repeated_line_fits,
)
from core.generator import AthleteProfile, NoiseModel, StepProtocol, simulate_step_test
from core.lactate_physiology import (
    PhysiologyParams,
    run_combined_test_mc,
    simulate_physiological_step_test,
    simulate_zone_step_responses,
    sweep_step_durations,
)
from core.lt1 import detect_all_lt1, run_lt1_monte_carlo
from core.spiro_generator import SpiroAthleteProfile, SpiroNoiseModel, SpiroStepProtocol, simulate_spiro_test
from core.spiro_smoothing import apply_spiro_smoothing
from core.spiro_thresholds import (
    detect_fatmax_all,
    detect_vt1_vslope,
    detect_vt2_ve_vco2,
    monte_carlo_spiro,
)
from core.theme import PALETTE

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. PALETTE integrity & repository-wide static key audit
# ---------------------------------------------------------------------------


def test_palette_keys_complete_and_audited_across_repo() -> None:
    """Every PALETTE[...] key referenced in the repo must exist and be a valid hex color."""
    assert cp.PALETTE is PALETTE
    required_core_keys = {
        "true_curve",
        "obs_points",
        "navy",
        "crimson",
        "forest",
        "gold",
        "uncertainty",
        "line1",
        "line2",
        "lt2",
        "amber",
        "emerald",
        "slate",
        "light_grid",
        "bg",
    }
    assert required_core_keys.issubset(PALETTE.keys())

    hex_re = re.compile(r"^#[0-9A-Fa-f]{6}$")
    for key, val in PALETTE.items():
        assert hex_re.match(val), f"PALETTE[{key!r}] is not a valid #RRGGBB color: {val!r}"

    py_files = sorted(
        list((REPO_ROOT / "core").glob("*.py"))
        + list((REPO_ROOT / "views").glob("*.py"))
        + list((REPO_ROOT / "scripts").glob("*.py"))
        + [REPO_ROOT / "app.py"]
    )
    missing: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "PALETTE"
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                if node.slice.value not in PALETTE:
                    missing.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno} -> {node.slice.value!r}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "PALETTE"
                and node.func.attr == "get"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                if node.args[0].value not in PALETTE:
                    missing.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno} -> {node.args[0].value!r}")

    assert not missing, f"Missing PALETTE keys found:\n" + "\n".join(missing)


# ---------------------------------------------------------------------------
# 2. Import every module in core/ and views/
# ---------------------------------------------------------------------------


def test_import_all_core_and_views_modules() -> None:
    """Every module in core/ and views/ must import cleanly."""
    st_logger = logging.getLogger("streamlit")
    prev_level = st_logger.level
    st_logger.setLevel(logging.ERROR)
    try:
        for pkg in ("core", "views"):
            for path in sorted((REPO_ROOT / pkg).glob("*.py")):
                mod_name = pkg if path.name == "__init__.py" else f"{pkg}.{path.stem}"
                mod = importlib.import_module(mod_name)
                assert mod is not None
    finally:
        st_logger.setLevel(prev_level)


# ---------------------------------------------------------------------------
# 3. Call every Plotly & Matplotlib plotting function with default data
# ---------------------------------------------------------------------------


def _assert_plotly_fig(fig: go.Figure, fn_name: str) -> None:
    assert isinstance(fig, go.Figure), f"{fn_name} did not return plotly.graph_objects.Figure"
    assert len(fig.data) > 0, f"{fn_name} returned an empty Plotly figure"


def _assert_mpl_fig(fig: Figure, fn_name: str) -> None:
    try:
        assert isinstance(fig, Figure), f"{fn_name} did not return matplotlib.figure.Figure"
        assert len(fig.axes) > 0, f"{fn_name} returned a Matplotlib figure with no axes"
    finally:
        plt.close(fig)


def test_all_plotting_functions_smoke() -> None:
    """Call every plot_* function across Foundations, Lactate, and Spiro modules."""
    called: set[tuple[str, str]] = set()

    def _call_plotly(mod_name: str, fn, *args, **kwargs) -> None:
        called.add((mod_name, fn.__name__))
        _assert_plotly_fig(fn(*args, **kwargs), fn.__name__)

    def _call_mpl(mod_name: str, fn, *args, **kwargs) -> None:
        called.add((mod_name, fn.__name__))
        _assert_mpl_fig(fn(*args, **kwargs), fn.__name__)

    # --- Module 0: Foundations ---
    est = simulate_mean_experiment(n=8, seed=42)
    cat = repeat_mean_experiments(n=8, n_repeats=20, seed=42)
    fit_small = simulate_linear_fit(n=4, seed=42)
    rep_small = simulate_repeated_line_fits(n=4, n_repeats=15, seed=42)
    fit_large = simulate_linear_fit(n=20, seed=42)
    rep_large = simulate_repeated_line_fits(n=20, n_repeats=15, seed=42)
    fit_curved = simulate_linear_fit(n=10, curvature=0.12, seed=42)

    _call_plotly("core.plotting_foundations", cpf.plot_mean_single_plotly, est)
    _call_plotly("core.plotting_foundations", cpf.plot_mean_caterpillar_plotly, cat)
    _call_mpl("core.plotting_foundations", cpf.plot_mean_caterpillar_mpl, cat)
    _call_plotly("core.plotting_foundations", cpf.plot_linear_fit_plotly, fit_small, repeated=rep_small)
    _call_mpl("core.plotting_foundations", cpf.plot_linear_fit_mpl, fit_small, repeated=rep_small)
    _call_mpl(
        "core.plotting_foundations",
        cpf.plot_sample_size_comparison_mpl,
        fit_small,
        rep_small,
        fit_large,
        rep_large,
    )
    _call_mpl(
        "core.plotting_foundations",
        cpf.plot_extrapolation_curvature_mpl,
        fit_small,
        fit_curved,
    )
    exp_lo = simulate_exponential_window_fit(fit_x_min=1.0, fit_x_max=6.0, seed=42)
    exp_hi = simulate_exponential_window_fit(fit_x_min=4.0, fit_x_max=9.0, seed=42)
    _call_plotly("core.plotting_foundations", cpf.plot_exponential_curvature_plotly, exp_hi)
    _call_mpl("core.plotting_foundations", cpf.plot_exponential_curvature_mpl, exp_lo, exp_hi)

    # --- Module 1: Lactate ---
    athlete = AthleteProfile()
    protocol = StepProtocol()
    noise = NoiseModel()
    data = simulate_step_test(athlete, protocol, noise, seed=42)
    ghost_runs = [simulate_step_test(athlete, protocol, noise, seed=100 + i) for i in range(3)]
    lt1_ests = detect_all_lt1(data.power_obs, data.lac_obs)
    lt1_mc = run_lt1_monte_carlo(athlete, protocol, noise, n_sim=25, seed=42)

    fit_95_lof = find_best_split(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        method="odr",
        cov_mode="lack_of_fit",
        interval_mode="95ci",
    )
    fit_95_meas = fit_piecewise_linear(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        split_idx=fit_95_lof.split_idx,
        method="odr",
        cov_mode="measurement",
        interval_mode="95ci",
    )
    fit_1s_meas = fit_piecewise_linear(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        split_idx=fit_95_lof.split_idx,
        method="odr",
        cov_mode="measurement",
        interval_mode="1sigma",
    )
    splits = sweep_all_splits(
        data.power_obs,
        data.lac_obs,
        data.power_sd,
        data.lac_sd,
        method="odr",
        cov_mode="lack_of_fit",
        interval_mode="95ci",
    )
    mc_fixed = run_lt2_monte_carlo(
        athlete,
        protocol,
        noise,
        n_sim=25,
        method="odr",
        split_mode="fixed",
        split_idx=fit_95_lof.split_idx,
        seed=42,
    )
    mc_auto = run_lt2_monte_carlo(
        athlete, protocol, noise, n_sim=25, method="odr", split_mode="auto", seed=43
    )

    protocol_b = StepProtocol(start_power=100.0, step_size=20.0, n_steps=14)
    data_b = simulate_step_test(athlete, protocol_b, noise, seed=44)
    fit_b = find_best_split(
        data_b.power_obs,
        data_b.lac_obs,
        data_b.power_sd,
        data_b.lac_sd,
        method="odr",
        cov_mode="lack_of_fit",
        interval_mode="95ci",
    )
    mc_b = run_lt2_monte_carlo(
        athlete,
        protocol_b,
        noise,
        n_sim=25,
        method="odr",
        split_mode="fixed",
        split_idx=fit_b.split_idx,
        seed=45,
    )

    _call_plotly("core.plotting", cp.plot_step_test_plotly, data, athlete, protocol, ghost_runs=ghost_runs)
    _call_mpl("core.plotting", cp.plot_step_test_mpl, data, athlete, protocol, ghost_runs=ghost_runs)
    _call_plotly("core.plotting", cp.plot_step_test_time_plotly, data, athlete, protocol, ghost_runs=ghost_runs)
    _call_mpl("core.plotting", cp.plot_step_test_time_mpl, data, athlete, protocol, ghost_runs=ghost_runs)
    _call_plotly("core.plotting", cp.plot_lt1_single_plotly, data, athlete, protocol, lt1_ests)
    _call_plotly("core.plotting", cp.plot_lt1_time_plotly, data, athlete, protocol, lt1_ests)
    _call_plotly("core.plotting", cp.plot_lt1_mc_plotly, lt1_mc)
    _call_mpl("core.plotting", cp.plot_lt1_combined_mpl, data, athlete, protocol, lt1_ests, lt1_mc)
    _call_plotly("core.plotting", cp.plot_piecewise_fit_plotly, data, fit_95_lof, athlete=athlete)
    _call_mpl("core.plotting", cp.plot_piecewise_fit_mpl, data, fit_95_lof, athlete=athlete)
    _call_plotly("core.plotting", cp.plot_piecewise_time_plotly, data, fit_95_lof, protocol, athlete=athlete, fan_fits=mc_fixed.sample_fits)
    _call_mpl("core.plotting", cp.plot_piecewise_time_mpl, data, fit_95_lof, protocol, athlete=athlete, fan_fits=mc_fixed.sample_fits)
    _call_mpl(
        "core.plotting",
        cp.plot_interval_comparison_mpl,
        data,
        fit_1s_meas,
        fit_95_meas,
        fit_95_lof,
        athlete=athlete,
    )
    _call_plotly(
        "core.plotting", cp.plot_split_sensitivity_plotly, splits, fit_95_lof.split_idx, data.power_obs
    )
    _call_mpl("core.plotting", cp.plot_split_sensitivity_mpl, splits, fit_95_lof.split_idx, data.power_obs)
    _call_plotly("core.plotting", cp.plot_lt2_monte_carlo_plotly, mc_fixed, mc_auto=mc_auto, single_fit=fit_95_lof)
    _call_mpl("core.plotting", cp.plot_lt2_monte_carlo_mpl, mc_fixed, mc_auto=mc_auto, single_fit=fit_95_lof)
    _call_mpl(
        "core.plotting",
        cp.plot_protocol_comparison_mpl,
        data,
        fit_95_lof,
        mc_fixed,
        "30 W steps",
        data_b,
        fit_b,
        mc_b,
        "20 W steps",
        athlete,
    )

    # --- Module 1 Part B: Lactate Physiology & Combined MC ---
    phys = PhysiologyParams()
    proto_b_time = StepProtocol.from_power_range(110.0, 440.0, 30.0, 180.0)
    dev_noise = NoiseModel.from_device_spec(0.15, 0.035, 2.0, 5.0)
    z_traces = simulate_zone_step_responses(phys, duration_s=600.0)
    sim_phys = simulate_physiological_step_test(proto_b_time, phys, noise=dev_noise, apply_device_noise=False)
    sweep_phys = sweep_step_durations(proto_b_time, phys, durations_s=(60, 180, 360), noise=dev_noise)
    comb_mc = run_combined_test_mc(proto_b_time, phys, dev_noise, n_sim=15, seed=42)

    _call_plotly("core.plotting", cp.plot_zone_kinetics_plotly, z_traces)
    _call_mpl("core.plotting", cp.plot_zone_kinetics_mpl, z_traces)
    _call_plotly("core.plotting", cp.plot_phys_step_test_plotly, sim_phys)
    _call_plotly("core.plotting", cp.plot_duration_curves_plotly, sweep_phys.simulations)
    _call_plotly("core.plotting", cp.plot_step_duration_shift_plotly, sweep_phys, active_duration_s=180.0)
    _call_mpl("core.plotting", cp.plot_step_duration_shift_mpl, sim_phys, sweep_phys)
    _call_plotly("core.plotting", cp.plot_combined_test_mc_plotly, comb_mc)
    _call_mpl("core.plotting", cp.plot_combined_test_mc_mpl, comb_mc)

    # --- Module 2: Spiroergometry ---
    sp_athlete = SpiroAthleteProfile()
    sp_protocol = SpiroStepProtocol()
    sp_noise = SpiroNoiseModel()
    sp_data = simulate_spiro_test(sp_protocol, sp_athlete, sp_noise, seed=42)
    sm_10 = apply_spiro_smoothing(sp_data, method="trailing_ma", window_s=10.0)
    sm_30 = apply_spiro_smoothing(sp_data, method="trailing_ma", window_s=30.0)
    sm_60 = apply_spiro_smoothing(sp_data, method="trailing_ma", window_s=60.0)
    vt1 = detect_vt1_vslope(sm_30)
    vt2 = detect_vt2_ve_vco2(sm_30, vt1_result=vt1)
    fatmax = detect_fatmax_all(sp_data, sm_30)
    sp_mc = monte_carlo_spiro(
        sp_protocol, sp_athlete, sp_noise, smoothing_method="trailing_ma", window_s=30.0, n_sim=12, seed=42
    )

    sp_neg = simulate_spiro_test(
        sp_protocol, sp_athlete, SpiroNoiseModel(co2_bias_pct=-2.0), seed=42
    )
    sp_pos = simulate_spiro_test(
        sp_protocol, sp_athlete, SpiroNoiseModel(co2_bias_pct=+2.0), seed=42
    )
    sm_neg = apply_spiro_smoothing(sp_neg, method="trailing_ma", window_s=30.0)
    sm_pos = apply_spiro_smoothing(sp_pos, method="trailing_ma", window_s=30.0)
    fm_neg = detect_fatmax_all(sp_neg, sm_neg)
    fm_pos = detect_fatmax_all(sp_pos, sm_pos)

    _call_plotly("core.plotting_spiro", cps.plot_spiro_clean_plotly, sp_data)
    _call_mpl("core.plotting_spiro", cps.plot_spiro_clean_mpl, sp_data)
    _call_plotly("core.plotting_spiro", cps.plot_spiro_disturbances_plotly, sp_data)
    _call_mpl("core.plotting_spiro", cps.plot_spiro_disturbances_mpl, sp_data)
    _call_plotly("core.plotting_spiro", cps.plot_spiro_smoothing_lab_plotly, sp_data, [sm_10, sm_30, sm_60])
    _call_mpl("core.plotting_spiro", cps.plot_spiro_smoothing_lab_mpl, sp_data, [sm_10, sm_30, sm_60])
    _call_plotly("core.plotting_spiro", cps.plot_spiro_vt1_report_plotly, sp_data, sm_30, vt1)
    _call_mpl("core.plotting_spiro", cps.plot_spiro_vt1_report_mpl, sp_data, sm_30, vt1)
    _call_plotly("core.plotting_spiro", cps.plot_spiro_vt2_report_plotly, sp_data, sm_30, vt2)
    _call_mpl("core.plotting_spiro", cps.plot_spiro_vt2_report_mpl, sp_data, sm_30, vt2)
    _call_plotly("core.plotting_spiro", cps.plot_spiro_vt_detection_plotly, sp_data, sm_30, vt1, vt2)
    _call_plotly("core.plotting_spiro", cps.plot_spiro_vt_mc_plotly, sp_mc)
    _call_mpl("core.plotting_spiro", cps.plot_spiro_vt_mc_mpl, sp_mc)
    _call_plotly("core.plotting_spiro", cps.plot_spiro_fatmax_plotly, sp_data, sm_30, fatmax)
    _call_plotly("core.plotting_spiro", cps.plot_spiro_fatmax_mc_plotly, sp_mc)
    _call_mpl("core.plotting_spiro", cps.plot_spiro_fatmax_mpl, sp_data, sm_30, fatmax, mc=sp_mc)
    _call_mpl(
        "core.plotting_spiro",
        cps.plot_spiro_fatmax_bias_mpl,
        sp_neg,
        sp_data,
        sp_pos,
        sm_neg,
        sm_30,
        sm_pos,
        fm_neg,
        fatmax,
        fm_pos,
    )

    # Guarantee 100% coverage of every public plot_* function in all plotting modules
    discovered: set[tuple[str, str]] = set()
    for mod in (cp, cpf, cps):
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if obj.__module__ == mod.__name__ and name.startswith("plot_"):
                discovered.add((mod.__name__, name))

    untested = discovered - called
    assert not untested, f"Untested plotting functions discovered: {sorted(untested)}"


# ---------------------------------------------------------------------------
# 4. Streamlit AppTest across app.py and every page in views/
# ---------------------------------------------------------------------------


def test_streamlit_apptest_navigation_all_pages() -> None:
    """Run app.py via AppTest and navigate through all 4 registered pages with zero exceptions."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, f"app.py (default home page) raised: {at.exception}"
    assert len(at.title) > 0

    for rel_path in (
        "views/foundations.py",
        "views/lactate.py",
        "views/spiro.py",
        "views/home.py",
    ):
        at.switch_page(rel_path).run()
        assert not at.exception, f"{rel_path} raised via st.navigation: {at.exception}"
        assert len(at.title) > 0, f"{rel_path} rendered without a title"


@pytest.mark.parametrize(
    "view_rel_path",
    [
        "views/foundations.py",
        "views/lactate.py",
        "views/spiro.py",
    ],
)
def test_streamlit_apptest_standalone_view_pages(view_rel_path: str) -> None:
    """Run each standalone analytical page directly via AppTest and assert zero exceptions."""
    at = AppTest.from_file(str(REPO_ROOT / view_rel_path), default_timeout=120)
    at.run()
    assert not at.exception, f"{view_rel_path} raised: {at.exception}"
    assert len(at.title) > 0


def test_streamlit_apptest_lactate_part_b_mode() -> None:
    """Switch views/lactate.py to Part B and assert all B1–B3 views render with zero exceptions."""
    at = AppTest.from_file(str(REPO_ROOT / "views/lactate.py"), default_timeout=120)
    at.run()
    assert not at.exception, f"views/lactate.py Part A raised: {at.exception}"
    at.radio(key="lac_track_selector").set_value(
        "Part B — Physiological Test-Related Uncertainty & Combined Monte Carlo"
    ).run()
    assert not at.exception, f"views/lactate.py Part B raised: {at.exception}"
    assert len(at.title) > 0
