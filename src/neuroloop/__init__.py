"""NeuroLoop: offline neural decoding and cursor trajectory replay.

This package exposes the main preprocessing, decoding, evaluation, and
trajectory functions used by the NeuroLoop analysis pipeline.
"""

from .preprocessing import (
    load_nwb_data,
    bin_neural_behavior,
    build_causal_history,
    split_trials,
)

from .decoding import (
    label_movement,
    fit_movement_classifier,
    select_ridge_velocity_model,
    predict_gated_velocity,
)

from .evaluation import (
    evaluate_decoder,
    calculate_per_trial_metrics,
    build_independent_test_summary,
    save_evaluation_outputs,
)

from .trajectory import (
    make_replay_dataframe,
    integrate_trial_trajectories,
    build_trajectory_replay,
    get_example_trial,
    save_trajectory_replay,
)

__all__ = [
    "load_nwb_data",
    "bin_neural_behavior",
    "build_causal_history",
    "split_trials",
    "label_movement",
    "fit_movement_classifier",
    "select_ridge_velocity_model",
    "predict_gated_velocity",
    "evaluate_decoder",
    "calculate_per_trial_metrics",
    "build_independent_test_summary",
    "save_evaluation_outputs",
    "make_replay_dataframe",
    "integrate_trial_trajectories",
    "build_trajectory_replay",
    "get_example_trial",
    "save_trajectory_replay",
]
