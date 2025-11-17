"""
Markov Chain Based Weather Prediction Engine

A Python package for building discrete-time Markov chain models
to predict weather states from daily weather data.
"""

__version__ = "0.1.0"

from .data import load_csv
from .states import to_state, df_to_states
from .estimation import (
    estimate_transition_matrix,
    stationary_distribution,
    log_likelihood,
    check_ergodicity,
    persistence_baseline_accuracy,
    confusion_matrix,
    time_series_cross_validation,
)
from .simulation import predict_next_day, simulate_chain
from .visuals import (
    plot_transition_heatmap,
    plot_stationary,
    plot_convergence_to_stationary,
    plot_confusion_matrix,
    plot_simulated_sequence,
)

__all__ = [
    "load_csv",
    "to_state",
    "df_to_states",
    "estimate_transition_matrix",
    "stationary_distribution",
    "log_likelihood",
    "check_ergodicity",
    "persistence_baseline_accuracy",
    "confusion_matrix",
    "time_series_cross_validation",
    "predict_next_day",
    "simulate_chain",
    "plot_transition_heatmap",
    "plot_stationary",
    "plot_convergence_to_stationary",
    "plot_confusion_matrix",
    "plot_simulated_sequence",
]

