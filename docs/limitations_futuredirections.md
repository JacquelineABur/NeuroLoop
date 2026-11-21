# Limitations

- **Offline data:** Neural activity and behavioral labels were recorded previously; the model was not tested in a live neural interface.
- **Movement-dominated performance:** Overall velocity error includes stationary samples. Moving-only error should also be reported because it is more demanding and more relevant to continuous cursor movement.
- **No online feedback:** Trajectory replay integrates decoded velocities without online correction. Integration error can accumulate over time.
- **No target-directed neural control:** A target-aware hybrid controller explored during development uses target direction for steering and should not be described as neural closed-loop control.
- **Single subject/session context:** Results from this recording do not establish generalization across animals, sessions, or recording hardware.
- **Independent test size:** The held-out test comprises 15 trials. Trial-level results should be shown to make variability visible.

## Future directions

1. Evaluate generalization across additional sessions and subjects.
2. Compare temporal neural features and alternative decoding architectures.
3. Quantify movement-only directional and speed errors in greater detail.
4. Implement online feedback-driven cursor control using decoded velocity as the control signal.
5. Evaluate latency, stability, and robustness under realistic neural-signal drift.

