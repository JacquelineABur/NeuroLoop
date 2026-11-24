## Limitations and Future Directions

### Limitations

- **Offline Evaluation Only:** Neural activity and hand kinematics were analyzed offline from a pre-recorded dataset; the decoder has not yet been deployed or tested in a real-time brain-computer interface.
- **Stationary-Period Influence on Aggregate Error:** Overall velocity error metrics pool active reaching bins with stationary hold periods, where near-zero ground-truth speeds make low error easier to achieve. Moving-only error metrics are therefore reported alongside aggregate scores to reflect active cursor-control difficulty.
- **Open-Loop Trajectory Integration Drift:** Reconstructed cursor trajectories rely on open-loop numerical integration of decoded velocities without visual or proprioceptive error correction, allowing small bin-level velocity errors to accumulate into spatial drift over time.
- **Absence of True Closed-Loop Neural Steering:** Any target-aware hybrid steering explored during prototyping incorporates known target coordinates and does not represent autonomous closed-loop neural control.
- **Single-Subject and Single-Session Scope:** All models were trained and evaluated on a single recording session from one subject (`sub-Jenkins`), which does not establish cross-session stability, inter-subject generalization, or robustness across recording hardware.
- **Limited Independent Test Sample Size:** The held-out test partition consists of 15 trials (760 time bins), making aggregate scores sensitive to individual outlier reaches; per-trial metrics are reported to expose trial-to-trial variability.

### Future Directions

- **Cross-Session and Cross-Subject Generalization:** Evaluate decoder transferability and alignment strategies across additional recording sessions, days, and subjects within the DANDI:000140 dataset and related reaching benchmarks.
- **Temporal Feature and Architecture Comparisons:** Benchmark the linear Ridge baseline against nonlinear and recurrent sequence models (e.g., Kalman filters, GRUs, or temporal convolutional networks) and systematically vary bin widths and causal history lengths.
- **Fine-Grained Active-Movement Error Decomposition:** Decompose moving-only decoding errors into angular direction error and speed magnitude error across reach directions and movement phases (acceleration vs. deceleration).
- **Closed-Loop Feedback Simulation:** Incorporate real-time visual feedback and closed-loop cursor dynamics in an interactive simulation environment using decoded velocity as the sole control signal.
- **Latency and Neural-Drift Robustness:** Profile end-to-end inference latency and evaluate adaptive recalibration methods under simulated electrode dropout and non-stationary neural firing drift.
