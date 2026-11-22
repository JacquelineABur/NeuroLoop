# Results

## Independent Test Evaluation

Neuroloop was evaluated on an independent test set consisting of 15-held out trials (760 time bins included). 
The test trials were kept separate from the data used for model fitting and development validation.
The final Ridge regression model used an alpha value of 300, and the movement classifier used a probability threshold of 0.50.

The system combines neural velocity decoding with a movement-classification gate. 
When movement is detected, the decoded velocity is passed through; when the classifier predicts a stationary state, the output velocity is suppressed.

## Movement Classification Performance

The movement classifier achieved 95.13% accuracy and an F1 score of 87.37% on the independent test set, which contained 621 stationary time bins and 139 movement time bins.

**Table 1: Independent Test Movement Classification Performance.**
| Metric | Result |
| :---- |  -----: |
| Accuracy | 95.13% |
| Precision | 83.12% |
| Recall | 92.09% |
| F1 Score | 87.37% |

<img width="591" height="457" alt="download" src="https://github.com/user-attachments/assets/a1601704-3b6d-42c4-affd-9fd63b18ba0f" />

**Figure 1: Independent Test Movement Classification**. Confusion matrix comparing actual vs. predicted movement states
across all 760 held-out test bins. The classifier correctly identifies 595 stationary bins and 128 moving bins, with 
26 false positives, and 11 false negatives (95.13% accuracy, 87.37% F1 score).

## Neural Velocity Decoding

The gated velocity decoder achieved an overall mean absolute error (MAE) of 0.03596 m/s and a root mean squared error (RMSE) of 0.09930 m/s.
A zero-velocity baseline was used as a comparison because it predicts no movement at every time bin. 
That baseline then had an MAE of 0.05077 m/s and an RMSE of 0.15322 m/s.
NeuroLoop therefore reduced MAE by 29.17% and RMSE by 35.19% relative to this baseline.
The gated decoder achieved a lower MAE than the baseline on 13 of the 15 independent test trials.

**Table 2. Independent Test Velocity Decoding Performance**

| Evaluation | MAE (m/s) | RMSE (m/s) |
| :--- | :---: | ---: |
| NeuroLoop Gated Decoder | 0.03596 | 0.09930 |
| Zero-velocity Baseline | 0.05077 | 0.15322 |
| Reduction vs. Baseline | 29.17% | 35.19% |

<img width="690" height="590" alt="download" src="https://github.com/user-attachments/assets/5f8a5cf9-8177-4a59-a572-6f0c3043714f" />

**Figure 2. Predicted vs. Actual Velocity on the Independent Test Set.**
Scatter plot of recorded vs. decoded X and Y hand velocities (m/s) on the independent test set. 
This shows a strong zero-velocity suppression near the origin and systematic amplitude underestimation along
the identity line at higher reach speeds.

<img width="690" height="490" alt="download" src="https://github.com/user-attachments/assets/a46db9ee-073b-46a9-bf79-bc5208529ce5" />

**Figure 3. NeuroLoop Performance Compared with the Zero-Velocity Baseline.**
Grouped bar chart comparing overall MAE and RMSE (m/s) on the 15 independent test trials. NeuroLoop (blue) outperforms 
the zero-velocity baseline (orange) on both metrics. Reducing MAE by 29.17% (0.03596 vs. 0.05077) 
and RMSE by 35.19% (0.09930 vs. 0.15322 m/s) 

## Stationary and Movement-Period Error
Overall error reflects both movement and non-movement samples because the movement gate suppresses decoded velocity 
during predicted stationary periods. To ensure a clear distinction, error was evaluated separately by movement state.

**Table 3. Independent Test Velocity Error by Movement State.**
| Test subset | MAE (m/s) | Samples |
|---|---:|---:|
| Stationary Periods | 0.00496 | 621 |
| Movement Periods | 0.17447 | 139 |

The low stationary-period MAE reflects the gate's ability to suppress velocity when the classifier predicts no movement.
The higher movement-period MAE shows that accurately decoding velocity during active movement remains
a key area for improvement. 
Therefore, the overall MAE should not be interpreted as movement-only decoding accuracy.

## Offline Cursor Trajectory Replay

Decoded velocities were integrated over time to reconstruct cursor trajectories for held-out trails.
The replay provides a visualization of how the decoded movement compares with the recorded cursor trajectory.

<img width="689" height="590" alt="download" src="https://github.com/user-attachments/assets/68f4109e-61d9-40d2-8554-dee28e2c4b84" />

**Figure 4. Offline Cursor Tragectory Replay: Example Test Trial.**
Comparison of integrated recorded hand velocity (blue) and integrated gated decoded velocity (orange) 
starting from the trial origin on test trial 1.
The decoded trajectory accurately captures the reach direction and stops cleanly without resting drift,
while underestimating total reach distance due to peak-speed attenuation.

This replay displays an offline reconstruction of cursor movement from recorded neural activity. 
It is not a real-time, closed-loop brain-computer interface. 
The decoder was not operating live, and the cursor trajectory was not used to provide online feedback to the subject.

## Summary

On this independent test set, NeuroLoop demonstrated strong movement-state classification and lower overall velocity error 
than a zero-velocity baseline. 
The movement gate was particularly effective at suppressing predicted velocity during stationary periods.
However, movement-only velocity error remains higher, indicating room for improvement in continous neural decoding.
These results are an initial evaluation using one recording session form one non-human primate. They do not establish generalization
across subjects, sessions, or recoding conditions.

## Reproducibility

- Dataset: DANDI:000140
- Recording: sub-Jenkins_ses-small_desc-train_behavior+ecephys.nwb
- Task: Center-out delayed reaching
- Neural population: M1 and PMd (142 recorded neurons)
- Temporal binning: 50 ms bins with 6-bin (300 ms) causal neural history
- Evaluation: Independent trial-level test split (60 fit / 25 validation / 15 test trials; random_state=42)



