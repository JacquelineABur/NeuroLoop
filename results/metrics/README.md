# Metrics

This directory contains machine-readable performance metrics from NeuroLoop's independent test evaluation.

All results are calculated on the held-out independent test set, consisting of **15 trials and 760 time bins**. The test set was kept separate from model fitting and validation.

## Files

### `independent_test_metrics.json`

Contains the overall performance metrics for the independent test set, including:

- Movement classification accuracy, precision, recall, and F1 score
- Gated velocity mean absolute error (MAE) and root mean squared error (RMSE)
- Zero-velocity baseline MAE and RMSE
- Percentage improvement over the baseline
- Moving-only and stationary-only velocity MAE

### `per_trial_metrics.csv`

Contains velocity decoding performance for each of the 15 independent test trials.

Columns include:

- `trial_id`: Identifier for the test trial
- `n_samples`: Number of time bins in the trial
- `decoder_mae_m_s`: Decoder velocity MAE
- `baseline_mae_m_s`: Zero-velocity baseline MAE
- `mae_improvement_pct`: Percentage improvement over the baseline

Positive improvement values indicate that the decoder outperformed the baseline. Negative values indicate that the baseline performed better.

## Evaluation Notes

- Results are reported on held-out test trials.
- The zero-velocity baseline predicts no movement.
- Velocity errors are reported in meters per second (m/s).
- Overall gated velocity metrics include both movement and stationary periods.
- Per-trial MAE comparisons provide additional insight into performance variability across trials.
