# **Methodology**

## **Project overview**

NeuroLoop is an offline neural-decoding and cursor-trajectory-replay pipeline that predicts two-dimensional hand velocity from motor-cortex spiking activity during a center-out delayed reaching task.

This document outlines the end-to-end workflow, including data extraction, neural feature engineering, movement-state classification, continuous velocity decoding, model evaluation, and offline cursor trajectory reconstruction.

## Table of Contents

- Constants & Hyperparameters
1. Data Ingestion and Signal Extraction
2. Event-Aligned Neural Activity Visualization
3. Temporal Binning and Neural Feature Engineering
4. Trial-Level Data Partitioning
5. Movement-State Classification
6. Continuous Velocity Decoding and Hyperparameter Tuning
7. Development-Validation Evaluation
8. Independent Test Evaluation and Baseline Benchmarking
9. Per-Trial Performance Analysis
10. Performance Visualization and Offline Cursor Replay

Table 1: Constants and Hyperparameters.
| Parameter | Variable | Value | Description |
| :--- | :---: | :---: | :--- |
| Temporal Bin Width | `BIN_WIDTH_S` | 0.05 s (50 ms) | Fixed window used to bin neural spike counts and average hand velocity. |
| Causal History Length | `HISTORY_BINS` | 6 bins (300 ms) | Number of preceding time bins used to construct neural features. |
| Neural Unit Count | — | 142 units | Recorded neural units across M1 and PMd. |
| Neural Feature Dimensions | — | 852 features | 6 preceding bins × 142 neural units. |
| Random Seed | `RANDOM_STATE` | 42 | Used for reproducible trial-level partitioning and classifier optimization. |
| Test Split Ratio | `test_size` | 0.20 | 15 of the 75 official training trials held out for independent testing. |
| Movement Speed Threshold | `MOVEMENT_SPEED_THRESHOLD` | 0.02 m/s | Velocity magnitude cutoff separating stationary and moving samples. |
| Movement Probability Threshold | `MOVEMENT_PROBABILITY_THRESHOLD` | 0.50 | Classifier probability cutoff used to gate velocity predictions. |
| Ridge Regularization Grid | `alpha_values` | [1, 10, 100, 300, 1000, 3000, 10000] | Candidate regularization strengths evaluated using validation data |

## **1. Dataset and Signal Extraction**

###  **Dataset and Environment Setup**

- **Archive:** DANDI Archive, DANDI:000140
- **Recording:** Jenkins, center-out reaching task
- **NWB asset:** `sub-Jenkins_ses-small_desc-train_behavior+ecephys.nwb`
- **Neural population:** 142 recorded units across primary motor cortex (M1) and dorsal premotor cortex (PMd).
- **Behavioral measurements:** Two-dimensional hand velocity (`hand_vel`).

### **Data Extraction**

1. Load the NWB File: Open the Neurodata Without Borders (NWB) file using PyNWB in read-only mode.
2. Retrieve Behavioral Data: Retrieve the raw X and Y hand-velocity measurements and their corresponding timestamps from the `hand_vel` interface.
3. Convert Velocity Units: Apply the conversion factor and offset stored in the NWB metadata to express velocity in meters per second (m/s).
4. Parse Neural Activity: Convert the NWB units table into a DataFrame and retrieve the spike timestamps associated with each of the 142 neural units.
5. Compile Trial Information: Load the trials table, including trial start and stop times, movement events, and original train/validation labels.
6. Verify Data Integrity: Inspect array dimensions, recording duration, neural-unit counts, and behavioral velocity ranges to confirm successful data extraction.

## **2. Event-Aligned Neural Activity Visualization**

1. Select a Trial and Movement Event: Isolate the first experimental trial and retrieve its movement onset timestamp (`move_onset_time`).
2. Define the Observation Window: Set a 2.5-second window spanning 1.5 seconds before and 1.0 second after movement onset.
3. Align Neural Spikes: Filter spike timestamps from the first 40 neural units to include only events within the observation window. Subtract movement onset so that all timestamps are relative to `t = 0`.
4. Generate the Spike Raster: Plot individual spike events against relative time, with neural-unit index on the y-axis.
5. Annotate Movement Onset: Add a vertical reference line at `t = 0` to identify movement onset.

## **3. Temporal Binning and Neural Feature Engineering**

### **Temporal Binning and Feature-Target Alignment**

1. Define Trial-Local Time Bins: Iterate through each trial using its start and stop timestamps, dividing the trial into fixed, non-overlapping 50 ms intervals. Discard incomplete intervals at the end of each trial.
2. Bin Neural Spike Counts: Use `np.histogram` to count the number of spikes from each neural unit within each time bin, producing a neural activity matrix.
3. Compute Mean Hand Velocity: Identify behavioral samples within each time bin and calculate the average two-dimensional hand velocity for that interval.
4. Assemble Feature and Target Matrices: Store the neural spike counts in `X_full` and the corresponding mean hand velocities in `Y_full`. Also retain trial IDs, split labels, and bin timestamps.
5. Validate the Binned Dataset: Confirm that the neural matrix contains 142 unit columns, the behavioral matrix contains two velocity dimensions, and all values are finite.

### **Causal Neural-History Feature Construction**

6. Organize Samples by Trial: Group binned samples by trial ID and sort them chronologically to ensure neural history does not cross trial boundaries.
7. Construct the 300 ms History Window: For each target bin, collect the six immediately preceding neural activity bins. The current target bin and any future neural activity are excluded.
8. Check Temporal Continuity: Verify that consecutive bins are separated by approximately 50 ms. Discard history windows containing missing or discontinuous bins.
9. Flatten Neural Features: Convert each history window from a 6 × 142 matrix into a single 852-dimensional feature vector.
10. Pair Features with Behavioral Targets: Match each neural-history feature vector with the corresponding two-dimensional hand velocity target, trial ID, split label, and timestamp.
11. Verify Feature Dimensions: Confirm that the final neural feature matrix contains 852 columns and that all feature and target arrays have matching sample counts.

## **4. Trial-Level Data Partitioning**

1. Identify Original Trial Groups: Separate the 75 official training trials from the 25 official validation trials.
2. Create an Independent Test Set: Split the 75 original training trials using `train_test_split`, with `test_size=0.20` and `RANDOM_STATE=42`. This produces 60 fitting trials and 15 held-out test trials.
3. Assign Feature and Target Matrices: Use trial IDs to create separate fitting, validation, and test datasets:
   - Fitting: 60 trials
   - Development validation: 25 trials
   - Independent test: 15 trials.
5. Prevent Trial Overlap: Verify that no trial appears in more than one partition, preventing overlapping neural-history windows from introducing trial-level data leakage.
6. Confirm Partition Sizes: Validate the final trial and sample counts before model training.

## **5. Movement-State Classification**

The first stage of NeuroLoop uses a binary classifier to distinguish between moving and stationary behavioral states. Its predictions are later used to gate the continuous velocity decoder.

1. Assign Movement Labels: Calculate the Euclidean magnitude of each two-dimensional hand-velocity vector. Apply `MOVEMENT_SPEED_THRESHOLD` to label samples as moving (1) or stationary (0).
2. Build the Classification Pipeline: Create a scikit-learn pipeline combining `StandardScaler` and `LogisticRegression` to standardize neural features and classify movement state.
3. Configure Class Balancing: Use `class_weight="balanced"` to account for differences in the number of moving and stationary samples. Set `max_iter=2000` and `random_state=42`.
4. Train the Classifier: Fit the pipeline using the fitting neural features (X_fit) and binary movement labels (`y_fit_movement`).
5. Predict Validation Probabilities: Estimate the probability of movement for each sample in the development-validation set (`X_val`).
6. Summarize Class Distribution: Record the number of moving and stationary fitting samples to assess the distribution of behavioral states.

## **6. Continuous Velocity Decoding and Hyperparameter Tuning**

The second stage predicts continuous X and Y hand velocity from neural activity using Ridge regression.
 
1. Define the Regularization Grid: Specify candidate Ridge regularization strengths using `alpha_values = [1, 10, 100, 300, 1000, 3000, 10000]`.
2. Build Standardized Ridge Pipelines: For each candidate alpha, construct a pipeline combining `StandardScaler` and `Ridge` regression.
3. Fit Candidate Models: Train each model using the fitting neural-history features (`X_fit`) and continuous hand-velocity targets (`Y_fit`).
4. Generate Validation Predictions: Use each trained model to predict two-dimensional hand velocity for the development-validation set.
5. Apply Movement-State Gating: Use the movement classifier's validation probabilities to suppress predicted velocity when the probability of movement falls below `MOVEMENT_PROBABILITY_THRESHOLD` (0.50).
6. Evaluate Candidate Models: Calculate mean two-dimensional Euclidean velocity error between the gated predictions and recorded validation velocities.
7. Select the Optimal Alpha: Identify the regularization strength with the lowest validation error and retain the corresponding trained velocity model. The independent test set is not used for model selection.

## **7. Development-Validation Evaluation**

1. Classify Binary Movement Predictions: Apply the 0.50 movement-probability threshold to classify validation samples as moving or stationary.
2. Generate Gated Velocity Predictions: Apply the selected Ridge model to the validation features and set predicted velocities to zero for samples classified as stationary.
3. Evaluate Movement Classification: Calculate accuracy, precision, recall, and F1 score by comparing predicted movement states with ground-truth labels.
4. Quantify Continuous Velocity Decoding: Calculate mean two-dimensional Euclidean velocity error, mean absolute error (MAE), root mean squared error (RMSE), and per-axis coefficient of determination (R²).
5. Review Validation Performance: Use validation results to assess the selected classifier and velocity decoder before evaluating the independent test set.

## **8. Independent Test Evaluation and Baseline Benchmarking**

1. Generate Independent Test Predictions: Apply the trained movement classifier and selected Ridge velocity model to the 15 held-out test trials.
2. Apply Movement-State Gating: Use the classifier's predicted movement probabilities to suppress velocity predictions below the 0.50 probability threshold.
3. Construct a Zero-Velocity Baseline: Generate a reference prediction that assumes zero hand velocity for every test sample.
4. Compare Velocity-Decoding Performance: Calculate MAE and RMSE for both NeuroLoop and the zero-velocity baseline. Calculate percentage error reduction to quantify performance relative to the baseline.
5. Evaluate Movement Classification: Compare predicted and ground-truth movement states using accuracy, precision, recall, F1 score, and a confusion matrix.
6. Analyze State-Specific Errors: Separate true moving and stationary samples to calculate their respective velocity errors. This helps distinguish performance during active movement from performance during rest.

## **9. Per-Trial Performance Analysis**

1. Isolate Individual Test Trials: Group independent test samples by trial ID to evaluate decoding performance across individual reaching trials.
2. Calculate Trial-Level Error: For each trial, calculate the gated decoder's MAE and the zero-velocity baseline's MAE.
3. Measure Relative Improvement: Determine the percentage reduction in MAE relative to the baseline for each trial.
4. Summarize Trial Consistency: Compile trial IDs, sample counts, decoder errors, baseline errors, and percentage improvements into a summary DataFrame.
5. Count Trials Outperforming the Baseline: Determine how many of the 15 independent test trials achieve lower MAE than the zero-velocity reference.

## **10. Performance Visualization and Offline Cursor Replay**

### **Independent Test Performance Figures**

1. Recorded vs. Decoded Velocity Scatter Plot: Plot ground-truth X and Y velocities against their corresponding gated decoder predictions. Include a diagonal reference line representing ideal predictions.
2. Movement-Classification Confusion Matrix: Generate a 2 × 2 confusion matrix comparing actual and predicted stationary and moving states. Annotate each cell with its sample count.
3. Decoder vs. Zero-Velocity Baseline Comparison: Generate a grouped bar chart comparing NeuroLoop and the zero-velocity baseline using MAE and RMSE.
4. Export Performance Figures: Save the figures at 300 DPI for inclusion in the project documentation.

### **Offline 2D Cursor Trajectory Reconstruction**

5. Assemble Trial Kinematic Data: Combine test trial IDs, timestamps, recorded velocities, gated decoded velocities, and movement probabilities into a structured DataFrame.
6. Integrate Velocity into Position: Initialize each trial at the relative origin (0, 0) and reconstruct two-dimensional displacement using forward Euler numerical integration:
   - `position[j] = position[j-1] + velocity[j-1] * dt`
8. Handle Timestamp Gaps: Hold the reconstructed position constant when a timestamp gap exceeds 1.5 times the expected 50 ms bin width.
9. Compare Recorded and Decoded Trajectories: Select an example independent test trial and plot the integrated recorded and decoded cursor paths on a two-dimensional plane using equal axis scaling.
10. Export the Cursor Replay Figure: Annotate the origin, label both displacement axes in meters, and save the resulting figure at 300 DPI.

## **Reproducibility**

The NeuroLoop pipeline was implemented in Python using NumPy, pandas, SciPy, Matplotlib, scikit-learn, and PyNWB.
The analysis uses the DANDI:000140 Jenkins center-out delayed reaching dataset. Neural activity was extracted from 142 units across M1 and PMd, binned into 50 ms intervals, and transformed into causal 300 ms neural-history features.
Model fitting, validation, and independent testing were performed using trial-level partitions. A fixed random seed (RANDOM_STATE=42) was used for reproducibility.
The independent test set was reserved for final performance evaluation and was not used for hyperparameter selection.

Scope: NeuroLoop demonstrates offline neural decoding and cursor-trajectory reconstruction. It does not represent a live, real-time, or closed-loop brain-computer interface.
