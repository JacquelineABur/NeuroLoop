"""Model fitting and prediction utilities for NeuroLoop.

This module implements the notebook's two-stage decoder:
1. Logistic-regression movement classification.
2. Ridge-regression 2D velocity decoding, selected using development
   validation data and gated by the movement classifier.
"""

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
MOVEMENT_SPEED_THRESHOLD = 0.02  # m/s
MOVEMENT_PROBABILITY_THRESHOLD = 0.50
DEFAULT_ALPHA_VALUES = (1, 10, 100, 300, 1000, 3000, 10000)


def label_movement(
    velocity_targets: np.ndarray,
    speed_threshold: float = MOVEMENT_SPEED_THRESHOLD,
) -> np.ndarray:
    """Label samples as moving (1) or stationary (0) from 2D velocity."""
    velocity_targets = np.asarray(velocity_targets, dtype=float)
    if velocity_targets.ndim != 2 or velocity_targets.shape[1] != 2:
        raise ValueError("velocity_targets must have shape (n_samples, 2).")
    if speed_threshold < 0:
        raise ValueError("speed_threshold must be non-negative.")

    return (
        np.linalg.norm(velocity_targets, axis=1) > speed_threshold
    ).astype(int)


def fit_movement_classifier(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    speed_threshold: float = MOVEMENT_SPEED_THRESHOLD,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, np.ndarray]:
    """Fit the standardized logistic-regression movement classifier.

    The classifier is trained only on the fitting partition. Returns the
    fitted sklearn pipeline and the binary movement labels used for fitting.
    """
    X_fit = np.asarray(X_fit)
    y_fit_movement = label_movement(Y_fit, speed_threshold)

    if X_fit.ndim != 2 or len(X_fit) != len(y_fit_movement):
        raise ValueError("X_fit and Y_fit must contain matching samples.")
    if np.unique(y_fit_movement).size < 2:
        raise ValueError(
            "Movement classifier requires both stationary and moving "
            "samples in the fitting partition."
        )

    movement_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        ),
    )
    movement_model.fit(X_fit, y_fit_movement)
    return movement_model, y_fit_movement


def select_ridge_velocity_model(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    val_movement_probability: np.ndarray,
    alpha_values: Iterable[float] = DEFAULT_ALPHA_VALUES,
    movement_probability_threshold: float = MOVEMENT_PROBABILITY_THRESHOLD,
) -> tuple[Any, int | float, pd.DataFrame, list[dict[str, Any]]]:
    """Select Ridge alpha using gated mean 2D error on validation data.

    Each candidate is fitted on the fitting partition. Its validation
    predictions are set to zero wherever the movement probability is below
    the supplied threshold. The candidate with the lowest mean 2D Euclidean
    error is returned. The independent test set is not used here.
    """
    X_fit = np.asarray(X_fit)
    Y_fit = np.asarray(Y_fit)
    X_val = np.asarray(X_val)
    Y_val = np.asarray(Y_val)
    val_movement_probability = np.asarray(val_movement_probability)

    if X_fit.ndim != 2 or X_val.ndim != 2:
        raise ValueError("X_fit and X_val must be two-dimensional.")
    if X_fit.shape[1] != X_val.shape[1]:
        raise ValueError("Fitting and validation feature counts must match.")
    if Y_fit.shape[1:] != (2,) or Y_val.shape[1:] != (2,):
        raise ValueError("Y_fit and Y_val must have shape (n_samples, 2).")
    if len(X_fit) != len(Y_fit) or len(X_val) != len(Y_val):
        raise ValueError("Each X partition must match its Y partition length.")
    if len(val_movement_probability) != len(Y_val):
        raise ValueError("Validation probabilities must match Y_val length.")

    candidates = list(alpha_values)
    if not candidates:
        raise ValueError("alpha_values must contain at least one value.")

    validation_model_results: list[dict[str, Any]] = []

    for alpha in candidates:
        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha),
        )
        model.fit(X_fit, Y_fit)

        raw_prediction = model.predict(X_val)
        gated_prediction = raw_prediction.copy()
        gated_prediction[
            val_movement_probability < movement_probability_threshold
        ] = 0.0

        mean_2d_error = np.linalg.norm(
            gated_prediction - Y_val, axis=1
        ).mean()

        validation_model_results.append({
            "alpha": alpha,
            "mean_2d_error_m_s": float(mean_2d_error),
            "model": model,
        })

    best_result = min(
        validation_model_results,
        key=lambda row: row["mean_2d_error_m_s"],
    )
    selected_alpha = best_result["alpha"]
    if isinstance(selected_alpha, np.integer):
        selected_alpha = int(selected_alpha)

    comparison = pd.DataFrame([
        {
            "alpha": row["alpha"],
            "mean_2d_error_m_s": row["mean_2d_error_m_s"],
        }
        for row in validation_model_results
    ])

    return (
        best_result["model"],
        selected_alpha,
        comparison,
        validation_model_results,
    )


def predict_gated_velocity(
    movement_model: Any,
    velocity_model: Any,
    X: np.ndarray,
    movement_probability_threshold: float = MOVEMENT_PROBABILITY_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Predict movement probability and gate 2D velocity predictions.

    Samples classified as stationary (probability below threshold) receive
    a zero-velocity prediction. The raw Ridge prediction is also returned.
    """
    X = np.asarray(X)
    movement_probability = movement_model.predict_proba(X)[:, 1]
    movement_prediction = (
        movement_probability >= movement_probability_threshold
    ).astype(int)

    raw_velocity = velocity_model.predict(X)
    gated_velocity = raw_velocity.copy()
    gated_velocity[movement_prediction == 0] = 0.0

    return {
        "movement_probability": movement_probability,
        "movement_prediction": movement_prediction,
        "raw_velocity": raw_velocity,
        "gated_velocity": gated_velocity,
    }
