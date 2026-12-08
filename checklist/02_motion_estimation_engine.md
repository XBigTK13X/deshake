# 02 - Motion Estimation Engine

Build a robust, sub-pixel global motion estimator and shot-boundary detector tailored to anime with post-processing camera shake.

- [x] Design shot-cut detection combining frame-difference/histogram/structural similarity with registration confidence so hard cuts and fades never bleed across shots
- [x] Implement sub-pixel background motion estimation resilient to foreground character animation (e.g., tiled/multi-region phase correlation or dense edge-weighted ECC/RANSAC with outlier rejection)
- [x] Support full similarity/affine transform estimation (dx, dy, and rotation/scale if Step 01 shows they are present)
- [x] Handle anime-specific edge cases: low-texture frames, dark scenes, flashes, static holds with animated mouths/eyes, and duplicate frames
- [x] Output structured per-frame motion telemetry (frame index, shot id, dx, dy, dtheta, ds, confidence, cut flag) for inspection and debugging
- [x] Benchmark estimation accuracy against synthetic known-shake ground truth (sub-0.05px error) and real Clevatess clips
