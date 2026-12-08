# 01 - Shake Signal Analysis

Understand and document the exact mathematical and visual characteristics of the studio's post-processing fake camera shake effect across Clevatess episodes.

- [x] Inspect stream metadata (video, audio, subtitles, attachments, chapters) for sample episodes in Season 1 and Season 2
- [x] Build an exploratory frame-by-frame diagnostic script that measures translation (dx, dy), rotation (dtheta), and scale (ds) using sub-pixel phase correlation and ECC/affine alignment
- [x] Sample multiple segments across Season 1 and Season 2 covering static dialogue shots, slow pans, fast pans, and scene cuts
- [x] Analyze cumulative trajectories, peak-to-peak amplitudes, frequency spectrum (FFT), and temporal cadence (every frame vs every 2nd/3rd frame)
- [x] Check whether the shake includes rotation or scale, or is pure 2D translation
- [x] Inspect frame borders during shake to determine how much margin/overscan exists and whether black/replicated edges appear
- [x] Diagnose specifically why `deshake_v2.py` (`stabilizer/`) failed to remove enough shake
- [x] Write a concise frame-by-frame signal analysis report in `docs/shake_analysis.md` documenting findings
