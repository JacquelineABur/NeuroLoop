In this section I will explain how this project was conducted.

Inside here will contain datasets, neural preprocessing, time binning, feature engineering, movement classification, Ridge regression, train/validation/test methodology

# Methodology

## Project overview

NeuroLoop is an offline neural-decoding and cursor-trajectory-replay project. It uses recorded motor-cortex spiking activity to estimate two-dimensional hand velocity during a center-out reaching task.

## Dataset

- **Archive:** DANDI Archive, DANDI:000140
- **Recording:** Jenkins, center-out reaching task
- **NWB asset:** `sub-Jenkins_ses-small_desc-train_behavior+ecephys.nwb`
- **Neural population:** 142 recorded units, as documented in the analysis notebook
- **Behavioral target:** two-dimensional hand velocity from the `hand_vel` behavioral time series

The notebook's download command identifies the dataset asset as `dandi://dandi/000140@0.220113.0408/sub-Jenkins/sub-Jenkins_ses-small_desc-train_behavior+ecephys.nwb`.

## Preprocessing and feature construction

1. Read the NWB file and extract unit spike times, trial boundaries, the official trial split labels, and hand-velocity samples.
2. Apply the NWB time-series conversion and offset to the recorded hand velocity.
3. Divide each trial into complete **50 ms** bins.
4. For each bin, count spikes from each of the 142 units and calculate the mean X/Y hand velocity in that same bin.
5. Construct a **300 ms neural-history window** from the six preceding 50 ms neural bins. The resulting feature vector contains `142 × 6 = 852` values and is used to predict the two-dimensional velocity in the next bin.
6. Discard history samples when the expected sequence contains a time gap. History windows are created within trials and do not cross trial boundaries.

## Trial-level data partitioning

The official validation trials remain the development-validation partition. The 75 trials labelled `train` are split by trial using `random_state=42` into:

- **60 fitting trials** for model fitting;
- **25 development-validation trials** for model selection and gate evaluation;
- **15 independent test trials** for final evaluation.

The notebook asserts the trial counts and checks that the partitions do not overlap. The independent test set is not used for fitting or hyperparameter selection.

## Movement classification

A sample is labelled as moving when the magnitude of its two-dimensional recorded velocity exceeds **0.02 m/s**. A standardized logistic-regression classifier with balanced class weights is trained on neural-history features only. A movement-probability threshold of **0.50** is used to gate the velocity output.

## Velocity decoding

Ridge regression is trained to predict two-dimensional hand velocity from the neural-history features. Candidate regularization values are `[1, 10, 100, 300, 1000, 3000, 10000]`. The selected alpha minimizes mean per-sample two-dimensional Euclidean velocity error after movement gating on the development-validation set.

## Independent evaluation

The final held-out test partition is evaluated once after model selection. Reported measures include movement-classification accuracy, precision, recall, and F1; gated velocity MAE and RMSE; the zero-velocity baseline MAE and RMSE; and moving-only and stationary-only velocity error. Per-trial error is compared against the zero-velocity baseline.

## Offline trajectory replay

Predicted and recorded velocities are integrated separately within each held-out trial. Position is reset to `(0, 0)` at the beginning of each trial. This is an offline visualization of decoded movement, not target acquisition or feedback-driven cursor control.

## Reproducibility

The analysis notebook is retained in `notebooks/neuroloop_analysis.ipynb`. The modular implementation is in `src/neuroloop/`, and `scripts/run_pipeline.py` is intended to run the reusable pipeline from a local NWB file. The modular pipeline must be executed and its outputs checked against the notebook before the repository is described as fully reproducible.
