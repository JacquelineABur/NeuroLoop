"""Offline cursor-trajectory reconstruction utilities for NeuroLoop.

This module reproduces the notebook's offline replay procedure: within each
independent test trial, integrate recorded and decoded 2D velocities using
forward Euler integration, reset positions to (0, 0) at trial start, and
hold position constant across gaps larger than 1.5 time bins.

This is trajectory visualization/replay, not online closed-loop control.
"""

from pathlib import Path

import numpy as np
import pandas as pd


BIN_WIDTH_S = 0.05


def make_replay_dataframe(
    trial_ids: np.ndarray,
    time_s: np.ndarray,
    actual_velocity: np.ndarray,
    decoded_velocity: np.ndarray,
    movement_probability: np.ndarray,
) -> pd.DataFrame:
    """Combine test-trial identifiers, timestamps, and actual/decoded velocity.

    The returned columns match the notebook's ``test_replay`` dataframe
    before trajectory integration.
    """
    trial_ids = np.asarray(trial_ids)
    time_s = np.asarray(time_s, dtype=float)
    actual_velocity = np.asarray(actual_velocity, dtype=float)
    decoded_velocity = np.asarray(decoded_velocity, dtype=float)
    movement_probability = np.asarray(movement_probability, dtype=float)

    n_samples = len(time_s)
    if trial_ids.ndim != 1 or len(trial_ids) != n_samples:
        raise ValueError("trial_ids must contain one ID per sample.")
    if actual_velocity.shape != (n_samples, 2):
        raise ValueError("actual_velocity must have shape (n_samples, 2).")
    if decoded_velocity.shape != (n_samples, 2):
        raise ValueError("decoded_velocity must have shape (n_samples, 2).")
    if movement_probability.ndim != 1 or len(movement_probability) != n_samples:
        raise ValueError(
            "movement_probability must contain one value per sample."
        )
    if n_samples == 0:
        raise ValueError("Cannot create a replay dataframe with no samples.")

    return pd.DataFrame({
        "trial_id": trial_ids,
        "time_s": time_s,
        "actual_vx": actual_velocity[:, 0],
        "actual_vy": actual_velocity[:, 1],
        "decoded_vx": decoded_velocity[:, 0],
        "decoded_vy": decoded_velocity[:, 1],
        "movement_probability": movement_probability,
    })


def integrate_trial_trajectories(
    replay_df: pd.DataFrame,
    bin_width_s: float = BIN_WIDTH_S,
) -> pd.DataFrame:
    """Integrate actual and decoded velocity independently within each trial.

    Position is initialized to (0, 0) for each trial. Forward Euler updates
    use the previous sample's velocity over the elapsed time interval.
    If an interval is non-positive or exceeds 1.5 * bin_width_s, position is
    held constant for that step, exactly as in the research notebook.
    """
    required_columns = {
        "trial_id",
        "time_s",
        "actual_vx",
        "actual_vy",
        "decoded_vx",
        "decoded_vy",
        "movement_probability",
    }
    missing = required_columns.difference(replay_df.columns)
    if missing:
        raise ValueError(
            f"replay_df is missing required columns: {sorted(missing)}"
        )
    if bin_width_s <= 0:
        raise ValueError("bin_width_s must be positive.")
    if replay_df.empty:
        raise ValueError("Cannot integrate an empty replay dataframe.")

    trajectory_rows = []

    for trial_id, group in replay_df.groupby("trial_id", sort=True):
        group = group.sort_values("time_s").copy()
        times = group["time_s"].to_numpy(dtype=float)
        actual_v = group[["actual_vx", "actual_vy"]].to_numpy(dtype=float)
        decoded_v = group[["decoded_vx", "decoded_vy"]].to_numpy(dtype=float)

        actual_pos = np.zeros_like(actual_v)
        decoded_pos = np.zeros_like(decoded_v)

        for j in range(1, len(group)):
            dt = times[j] - times[j - 1]
            if 0 < dt <= bin_width_s * 1.5:
                actual_pos[j] = (
                    actual_pos[j - 1] + actual_v[j - 1] * dt
                )
                decoded_pos[j] = (
                    decoded_pos[j - 1] + decoded_v[j - 1] * dt
                )
            else:
                actual_pos[j] = actual_pos[j - 1]
                decoded_pos[j] = decoded_pos[j - 1]

        group["actual_x_m"] = actual_pos[:, 0]
        group["actual_y_m"] = actual_pos[:, 1]
        group["decoded_x_m"] = decoded_pos[:, 0]
        group["decoded_y_m"] = decoded_pos[:, 1]
        trajectory_rows.append(group)

    return pd.concat(trajectory_rows, ignore_index=True)


def build_trajectory_replay(
    trial_ids: np.ndarray,
    time_s: np.ndarray,
    actual_velocity: np.ndarray,
    decoded_velocity: np.ndarray,
    movement_probability: np.ndarray,
    bin_width_s: float = BIN_WIDTH_S,
) -> pd.DataFrame:
    """Create the full replay dataframe, including integrated positions."""
    replay_df = make_replay_dataframe(
        trial_ids=trial_ids,
        time_s=time_s,
        actual_velocity=actual_velocity,
        decoded_velocity=decoded_velocity,
        movement_probability=movement_probability,
    )
    return integrate_trial_trajectories(
        replay_df=replay_df,
        bin_width_s=bin_width_s,
    )


def get_example_trial(
    trajectory_df: pd.DataFrame,
    trial_id: int | str | None = None,
) -> pd.DataFrame:
    """Return one trial for plotting; defaults to the first trial in the data."""
    if trajectory_df.empty:
        raise ValueError("trajectory_df is empty.")
    if "trial_id" not in trajectory_df.columns:
        raise ValueError("trajectory_df must contain a trial_id column.")

    if trial_id is None:
        trial_id = trajectory_df["trial_id"].iloc[0]

    example = trajectory_df[trajectory_df["trial_id"] == trial_id].copy()
    if example.empty:
        raise KeyError(f"Trial {trial_id!r} was not found in trajectory_df.")
    return example.sort_values("time_s").reset_index(drop=True)


def save_trajectory_replay(
    trajectory_df: pd.DataFrame,
    output_path: str | Path = "results/metrics/independent_test_trajectories.csv",
) -> Path:
    """Save all independent-test replay samples and integrated positions."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_df.to_csv(output_path, index=False)
    return output_path
