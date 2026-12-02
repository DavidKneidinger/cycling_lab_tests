"""Core package for Module 1: Lactate Step-Test Uncertainty Explorer."""

from core.generator import (
    ATHLETE_PRESETS,
    NOISE_PRESETS,
    AthleteProfile,
    NoiseModel,
    StepProtocol,
    StepTestData,
    simulate_step_test,
)
from core.lt1 import (
    LT1_METHOD_LABELS,
    LT1Estimate,
    LT1MethodMCStats,
    LT1MonteCarloResult,
    detect_all_lt1,
    run_lt1_monte_carlo,
    true_lt1_references,
)
from core.fitting import (
    LineFitResult,
    LT2MonteCarloResult,
    PiecewiseFitResult,
    find_best_split,
    fit_piecewise_linear,
    fit_single_line,
    line_prediction_variance,
    run_lt2_monte_carlo,
    sweep_all_splits,
    welch_satterthwaite_dof,
)

__all__ = [
    "ATHLETE_PRESETS",
    "NOISE_PRESETS",
    "AthleteProfile",
    "NoiseModel",
    "StepProtocol",
    "StepTestData",
    "simulate_step_test",
    "LT1_METHOD_LABELS",
    "LT1Estimate",
    "LT1MethodMCStats",
    "LT1MonteCarloResult",
    "detect_all_lt1",
    "run_lt1_monte_carlo",
    "true_lt1_references",
    "LineFitResult",
    "LT2MonteCarloResult",
    "PiecewiseFitResult",
    "find_best_split",
    "fit_piecewise_linear",
    "fit_single_line",
    "line_prediction_variance",
    "run_lt2_monte_carlo",
    "sweep_all_splits",
    "welch_satterthwaite_dof",
]
