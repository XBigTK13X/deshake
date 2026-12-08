# 03 - Trajectory Solver and Pan Preservation

Separate unwanted post-processing fake camera shake from intentional camera pans, tilts, and zooms without introducing drift or warping pans.

- [x] Reconstruct per-shot cumulative camera trajectories and eliminate cumulative integration drift via anchor/keyframe verification where applicable
- [x] Classify shots or sub-shot segments (static hold vs intentional pan/tilt/zoom) using velocity, displacement, and directional coherence
- [x] Implement static-shot locking that removes both high-frequency jitter and low-frequency wander/bobbing completely
- [x] Implement pan-preserving trajectory smoothing (e.g., L1 trend / Savitzky-Golay / Butterworth low-pass / spline fitting tuned to the measured shake frequency band) so full pans stay smooth and unbroken
- [x] Compute per-shot or global minimal safe crop/zoom margin (or smart border fill) to eliminate border artifacts from stabilization shifts
- [x] Verify solver output on static shots (near-zero residual motion) and panning shots (smooth constant/gradual velocity, preserved total pan distance)
