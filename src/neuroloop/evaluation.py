"""Evaluation and result-export utilities for NeuroLoop.

Implements the independent-test calculations from the research notebook:
movement-classification metrics, gated velocity errors, zero-velocity
baseline comparisons, moving/stationary error breakdowns, and per-trial
metrics with JSON/CSV export.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)


def evaluate_decoder(
    Y_true: np.ndarray,
    gated_velocity: np.ndarray,
    movement_prediction: np.ndarray,
    movement_speed_threshold: float = 0.02,
) -> dict[str, Any]:
    """Calculate movement and velocity metrics for one evaluation partition.

    Velocity MAE/RMSE use sklearn's default uniform averaging across the
    two velocity dimensions, matching the notebook. The moving-only and
    stationary-only MAEs are also reported to make the effect of stationary
    samples visible.
    """
    Y_true = np.asarray(Y_true, dtype=float)
    gated_velocity = np.asarray(gated_velocity, dtype=float)
    movement_prediction = np.asarray(movement_prediction, dtype=int)

    if Y_true.ndim != 2 or Y_true.shape[1] != 2:
        raise ValueError("Y_true must have shape (n_samples, 2).")
    if gated_velocity.shape != Y_true.shape:
        raise ValueError("gated_velocity must have the same shape as Y_true.")
    if movement_prediction.ndim != 1 or len(movement_prediction) != len(Y_true):
        raise ValueError("movement_prediction must have one label per sample.")
    if len(Y_true) == 0:
        raise ValueError("Cannot evaluate an empty partition.")

    y_true_movement = (
        np.linalg.norm(Y_true, axis=1) > movement_speed_threshold
    ).astype(int)

    zero_velocity = np.zeros_like(Y_true)
    test_mae = mean_absolute_error(Y_true, gated_velocity)
    test_rmse = float(np.sqrt(mean_squared_error(Y_true, gated_velocity)))
    baseline_mae = mean_absolute_error(Y_true, zero_velocity)
    baseline_rmse = float(np.sqrt(mean_squared_error(Y_true, zero_velocity)))

    mae_improvement_pct = (
        (1 - test_mae / baseline_mae) * 100 if baseline_mae > 0 else np.nan
    )
    rmse_improvement_pct = (
        (1 - test_rmse / baseline_rmse) * 100
        if baseline_rmse > 0 else np.nan
    )

    moving_mask = y_true_movement == 1
    stationary_mask = ~moving_mask

    moving_only_mae = (
        mean_absolute_error(Y_true[moving_mask], gated_velocity[moving_mask])
        if moving_mask.any() else np.nan
    )
    stationary_only_mae = (
        mean_absolute_error(
            Y_true[stationary_mask], gated_velocity[stationary_mask]
        )
        if stationary_mask.any() else np.nan
    )

    cm = confusion_matrix(
        y_true_movement, movement_prediction, labels=[0, 1]
    )
    report = classification_report(
        y_true_movement,
        movement_prediction,
        labels=[0, 1],
        target_names=["Stationary", "Moving"],
        zero_division=0,
        output_dict=True,
    )

    return {
        "n_samples": int(len(Y_true)),
        "movement_accuracy": float(
            accuracy_score(y_true_movement, movement_prediction)
        ),
        "movement_precision": float(
            precision_score(
                y_true_movement, movement_prediction, zero_division=0
            )
        ),
        "movement_recall": float(
            recall_score(
                y_true_movement, movement_prediction, zero_division=0
            )
        ),
        "movement_f1": float(
            f1_score(y_true_movement, movement_prediction, zero_division=0)
        ),
        "gated_velocity_mae_m_s": float(test_mae),
        "gated_velocity_rmse_m_s": float(test_rmse),
        "zero_velocity_baseline_mae_m_s": float(baseline_mae),
        "zero_velocity_baseline_rmse_m_s": float(baseline_rmse),
        "mae_improvement_pct": float(mae_improvement_pct),
        "rmse_improvement_pct": float(rmse_improvement_pct),
        "moving_samples": int(moving_mask.sum()),
        "stationary_samples": int(stationary_mask.sum()),
        "moving_only_mae_m_s": float(moving_only_mae),
        "stationary_only_mae_m_s": float(stationary_only_mae),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "y_true_movement": y_true_movement,
    }


def calculate_per_trial_metrics(
    Y_true: np.ndarray,
    gated_velocity: np.ndarray,
    trial_ids: np.ndarray,
) -> pd.DataFrame:
    """Calculate decoder-versus-zero-velocity MAE for each test trial."""
    Y_true = np.asarray(Y_true, dtype=float)
    gated_velocity = np.asarray(gated_velocity, dtype=float)
    trial_ids = np.asarray(trial_ids)

    if Y_true.ndim != 2 or Y_true.shape[1] != 2:
        raise ValueError("Y_true must have shape (n_samples, 2).")
    if gated_velocity.shape != Y_true.shape:
        raise ValueError("gated_velocity must have the same shape as Y_true.")
    if trial_ids.ndim != 1 or len(trial_ids) != len(Y_true):
        raise ValueError("trial_ids must contain one ID per sample.")

    trial_results = []
    for trial_id in np.unique(trial_ids):
        trial_mask = trial_ids == trial_id
        y_true_trial = Y_true[trial_mask]
        y_pred_trial = gated_velocity[trial_mask]
        y_zero_trial = np.zeros_like(y_true_trial)

        decoder_trial_mae = mean_absolute_error(
            y_true_trial, y_pred_trial
        )
        baseline_trial_mae = mean_absolute_error(
            y_true_trial, y_zero_trial
        )

        trial_results.append({
            "trial_id": int(trial_id),
            "samples": int(trial_mask.sum()),
            "decoder_MAE_m_s": float(decoder_trial_mae),
            "baseline_MAE_m_s": float(baseline_trial_mae),
            "MAE_improvement_pct": (
                float((1 - decoder_trial_mae / baseline_trial_mae) * 100)
                if baseline_trial_mae > 0 else np.nan
            ),
        })

    if not trial_results:
        raise ValueError("No per-trial results could be calculated.")

    return pd.DataFrame(trial_results).sort_values(
        "trial_id"
    ).reset_index(drop=True)


def build_independent_test_summary(
    metrics: dict[str, Any],
    test_trial_count: int,
    selected_ridge_alpha: float,
    movement_probability_threshold: float = 0.50,
    movement_speed_threshold_m_s: float = 0.02,
    dataset: str = "DANDI:000140",
    recording: str = "Jenkins center-out reaching",
) -> dict[str, Any]:
    """Build the notebook-style independent-test JSON summary.

    Non-scalar diagnostic fields (confusion matrix, report, labels) are
    intentionally excluded from this compact summary file.
    """
    summary = {
        "dataset": dataset,
        "recording": recording,
        "split": "independent_test",
        "test_trials": int(test_trial_count),
        "test_samples": int(metrics["n_samples"]),
        "selected_ridge_alpha": (
            int(selected_ridge_alpha)
            if float(selected_ridge_alpha).is_integer()
            else float(selected_ridge_alpha)
        ),
        "movement_probability_threshold": float(
            movement_probability_threshold
        ),
        "movement_speed_threshold_m_s": float(
            movement_speed_threshold_m_s
        ),
    }

    metric_keys = (
        "movement_accuracy",
        "movement_precision",
        "movement_recall",
        "movement_f1",
        "gated_velocity_mae_m_s",
        "gated_velocity_rmse_m_s",
        "zero_velocity_baseline_mae_m_s",
        "zero_velocity_baseline_rmse_m_s",
        "mae_improvement_pct",
        "rmse_improvement_pct",
        "moving_only_mae_m_s",
        "stationary_only_mae_m_s",
    )
    for key in metric_keys:
        value = metrics[key]
        summary[key] = float(value)

    return summary


def save_evaluation_outputs(
    independent_test_summary: dict[str, Any],
    per_trial_metrics: pd.DataFrame,
    output_dir: str | Path = "results/metrics",
) -> dict[str, Path]:
    """Save the independent-test summary JSON and per-trial metrics CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "independent_test_metrics.json"
    csv_path = output_dir / "per_trial_metrics.csv"

    # Convert non-finite floats to JSON null rather than non-standard NaN.
    def json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [json_safe(item) for item in value]
        if isinstance(value, (float, np.floating)):
            return float(value) if np.isfinite(value) else None
        if isinstance(value, (int, np.integer)):
            return int(value)
        return value

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(independent_test_summary), f, indent=4)

    per_trial_export = per_trial_metrics.rename(columns={
        "samples": "n_samples",
        "decoder_MAE_m_s": "decoder_mae_m_s",
        "baseline_MAE_m_s": "baseline_mae_m_s",
        "MAE_improvement_pct": "mae_improvement_pct",
    })
    per_trial_export.to_csv(csv_path, index=False)

    return {"json": json_path, "csv": csv_path}
