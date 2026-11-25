"""Preprocessing utilities for the NeuroLoop offline neural-decoding pipeline.

The functions in this module preserve the preprocessing logic used in the
NeuroLoop research notebook:
- 50 ms trial-local spike-count and hand-velocity bins
- Six-bin (300 ms) causal neural-history features
- Trial-level fitting, validation, and independent-test partitions
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
BIN_WIDTH_S = 0.05
HISTORY_BINS = 6
EXPECTED_NEURAL_UNITS = 142


def load_nwb_data(nwb_path: str | Path) -> dict[str, Any]:
    """Load trial metadata, neural spike times, and converted hand velocity.

    Parameters
    ----------
    nwb_path:
        Path to the downloaded NWB file.

    Returns
    -------
    dict
        Contains ``trials_df``, ``unit_spike_times``, ``velocity_times``,
        ``velocity_m_s``, and basic NWB metadata.
    """
    nwb_path = Path(nwb_path)
    if not nwb_path.exists():
        raise FileNotFoundError(f"NWB file not found: {nwb_path}")

    with NWBHDF5IO(str(nwb_path), "r", load_namespaces=True) as io:
        nwb = io.read()

        behavior = nwb.processing["behavior"]
        hand_vel_series = behavior.data_interfaces["hand_vel"]

        velocity_raw = np.asarray(hand_vel_series.data[:], dtype=float)
        velocity_times = np.asarray(hand_vel_series.timestamps[:], dtype=float)
        velocity_m_s = (
            velocity_raw * float(hand_vel_series.conversion)
            + float(hand_vel_series.offset)
        )

        units_df = nwb.units.to_dataframe()
        trials_df = nwb.trials.to_dataframe()
        unit_spike_times = [
            np.asarray(spikes, dtype=float)
            for spikes in units_df["spike_times"].values
        ]

        metadata = {
            "session_description": nwb.session_description,
            "identifier": nwb.identifier,
            "neural_unit_count": len(unit_spike_times),
            "trial_count": len(trials_df),
            "velocity_unit": hand_vel_series.unit,
            "velocity_conversion": float(hand_vel_series.conversion),
            "velocity_offset": float(hand_vel_series.offset),
        }

    if velocity_m_s.ndim != 2 or velocity_m_s.shape[1] != 2:
        raise ValueError(
            "Expected hand velocity to have two columns (X and Y); "
            f"received shape {velocity_m_s.shape}."
        )
    if len(unit_spike_times) == 0:
        raise ValueError("The NWB file contains no neural units.")

    return {
        "trials_df": trials_df,
        "unit_spike_times": unit_spike_times,
        "velocity_times": velocity_times,
        "velocity_m_s": velocity_m_s,
        "metadata": metadata,
    }


def bin_neural_behavior(
    trials_df: pd.DataFrame,
    unit_spike_times: list[np.ndarray],
    velocity_times: np.ndarray,
    velocity_m_s: np.ndarray,
    bin_width_s: float = BIN_WIDTH_S,
    expected_neural_units: int | None = EXPECTED_NEURAL_UNITS,
) -> dict[str, np.ndarray]:
    """Create trial-local spike-count bins aligned to mean 2D hand velocity.

    Partial bins at the end of each trial are discarded. Bins without any
    behavioral velocity samples are skipped, matching the research notebook.
    """
    if bin_width_s <= 0:
        raise ValueError("bin_width_s must be positive.")
    if velocity_m_s.ndim != 2 or velocity_m_s.shape[1] != 2:
        raise ValueError("velocity_m_s must have shape (n_samples, 2).")
    if len(velocity_times) != len(velocity_m_s):
        raise ValueError("velocity_times and velocity_m_s must have equal length.")

    x_rows, y_rows = [], []
    split_rows, trial_rows, time_rows = [], [], []

    for trial_id, trial in trials_df.iterrows():
        trial_start = float(trial["start_time"])
        trial_stop = float(trial["stop_time"])
        trial_split = str(trial["split"])

        n_bins_trial = int(np.floor((trial_stop - trial_start) / bin_width_s))
        edges = trial_start + np.arange(n_bins_trial + 1) * bin_width_s

        trial_counts = np.zeros(
            (n_bins_trial, len(unit_spike_times)), dtype=np.float32
        )
        for unit_idx, spikes in enumerate(unit_spike_times):
            in_trial = spikes[
                (spikes >= trial_start) & (spikes < edges[-1])
            ]
            trial_counts[:, unit_idx], _ = np.histogram(in_trial, bins=edges)

        for bin_idx in range(n_bins_trial):
            t0, t1 = edges[bin_idx], edges[bin_idx + 1]
            vel_mask = (velocity_times >= t0) & (velocity_times < t1)
            if not np.any(vel_mask):
                continue

            x_rows.append(trial_counts[bin_idx])
            y_rows.append(velocity_m_s[vel_mask].mean(axis=0))
            split_rows.append(trial_split)
            trial_rows.append(trial_id)
            time_rows.append((t0 + t1) / 2)

    if not x_rows:
        raise ValueError("No valid neural/behavioral bins were generated.")

    x_full = np.asarray(x_rows, dtype=np.float32)
    y_full = np.asarray(y_rows, dtype=np.float32)
    split_full = np.asarray(split_rows)
    trial_full = np.asarray(trial_rows)
    time_full = np.asarray(time_rows)

    if expected_neural_units is not None and x_full.shape[1] != expected_neural_units:
        raise AssertionError(
            f"Expected {expected_neural_units} neural units, "
            f"got {x_full.shape[1]}."
        )
    if y_full.shape[1] != 2:
        raise AssertionError("Expected two velocity target dimensions.")
    if not np.isfinite(x_full).all() or not np.isfinite(y_full).all():
        raise AssertionError("Neural features and velocity targets must be finite.")

    return {
        "X_full": x_full,
        "Y_full": y_full,
        "split_full": split_full,
        "trial_full": trial_full,
        "time_full": time_full,
    }


def build_causal_history(
    X_full: np.ndarray,
    Y_full: np.ndarray,
    split_full: np.ndarray,
    trial_full: np.ndarray,
    time_full: np.ndarray,
    history_bins: int = HISTORY_BINS,
    bin_width_s: float = BIN_WIDTH_S,
) -> dict[str, np.ndarray]:
    """Build flattened causal neural-history features independently per trial.

    Each target is paired with the immediately preceding ``history_bins``
    neural bins. The target bin itself and future bins are not included.
    Windows interrupted by missing/nonconsecutive bins are discarded.
    """
    if history_bins < 1:
        raise ValueError("history_bins must be at least 1.")

    n_rows = len(X_full)
    if not all(
        len(array) == n_rows
        for array in (Y_full, split_full, trial_full, time_full)
    ):
        raise ValueError("All input arrays must have the same number of rows.")

    x_hist_rows, y_hist_rows = [], []
    split_hist_rows, trial_hist_rows, time_hist_rows = [], [], []

    for trial_id in np.unique(trial_full):
        trial_idx = np.where(trial_full == trial_id)[0]
        trial_idx = trial_idx[np.argsort(time_full[trial_idx])]

        for j in range(history_bins, len(trial_idx)):
            history_idx = trial_idx[j - history_bins:j]
            target_idx = trial_idx[j]

            sequence_times = time_full[np.append(history_idx, target_idx)]
            if not np.allclose(
                np.diff(sequence_times), bin_width_s, atol=1e-6
            ):
                continue

            x_hist_rows.append(X_full[history_idx].reshape(-1))
            y_hist_rows.append(Y_full[target_idx])
            split_hist_rows.append(split_full[target_idx])
            trial_hist_rows.append(trial_full[target_idx])
            time_hist_rows.append(time_full[target_idx])

    if not x_hist_rows:
        raise ValueError("No valid causal history windows were generated.")

    x_hist = np.asarray(x_hist_rows, dtype=np.float32)
    y_hist = np.asarray(y_hist_rows, dtype=np.float32)
    split_hist = np.asarray(split_hist_rows)
    trial_hist = np.asarray(trial_hist_rows)
    time_hist = np.asarray(time_hist_rows)

    expected_features = X_full.shape[1] * history_bins
    if x_hist.shape[1] != expected_features:
        raise AssertionError(
            f"Expected {expected_features} history features, "
            f"got {x_hist.shape[1]}."
        )
    if not (
        len(x_hist) == len(y_hist) == len(split_hist)
        == len(trial_hist) == len(time_hist)
    ):
        raise AssertionError("History feature and metadata lengths do not match.")

    return {
        "X_hist": x_hist,
        "Y_hist": y_hist,
        "split_hist": split_hist,
        "trial_hist": trial_hist,
        "time_hist": time_hist,
    }


def split_trials(
    X_hist: np.ndarray,
    Y_hist: np.ndarray,
    split_hist: np.ndarray,
    trial_hist: np.ndarray,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Create non-overlapping fitting, validation, and independent-test sets.

    The official ``train`` trials are split into fitting and test trials.
    Official ``val`` trials remain the development-validation set.
    """
    n_rows = len(X_hist)
    if not all(
        len(array) == n_rows for array in (Y_hist, split_hist, trial_hist)
    ):
        raise ValueError("All input arrays must have the same number of rows.")

    train_trial_ids = np.array(
        sorted(np.unique(trial_hist[split_hist == "train"]))
    )
    val_trial_ids_array = np.array(
        sorted(np.unique(trial_hist[split_hist == "val"]))
    )

    fit_trial_array, test_trial_array = train_test_split(
        train_trial_ids,
        test_size=test_size,
        random_state=random_state,
    )

    fit_trial_ids = set(fit_trial_array.tolist())
    test_trial_ids = set(test_trial_array.tolist())
    val_trial_ids = set(val_trial_ids_array.tolist())

    fit_mask = np.isin(trial_hist, list(fit_trial_ids))
    val_mask = split_hist == "val"
    test_mask = np.isin(trial_hist, list(test_trial_ids))

    fit_observed = set(np.unique(trial_hist[fit_mask]).tolist())
    val_observed = set(np.unique(trial_hist[val_mask]).tolist())
    test_observed = set(np.unique(trial_hist[test_mask]).tolist())

    assert fit_observed == fit_trial_ids
    assert val_observed == val_trial_ids
    assert test_observed == test_trial_ids
    assert fit_trial_ids.isdisjoint(val_trial_ids)
    assert fit_trial_ids.isdisjoint(test_trial_ids)
    assert val_trial_ids.isdisjoint(test_trial_ids)

    return {
        "X_fit": X_hist[fit_mask],
        "Y_fit": Y_hist[fit_mask],
        "X_val": X_hist[val_mask],
        "Y_val": Y_hist[val_mask],
        "X_test": X_hist[test_mask],
        "Y_test": Y_hist[test_mask],
        "fit_mask": fit_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "fit_trial_ids": fit_trial_ids,
        "val_trial_ids": val_trial_ids,
        "final_test_trial_ids": test_trial_ids,
    }
