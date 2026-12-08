# Clevatess Post-Processing Fake Camera Shake Analysis

## 1. Source Stream Profile

Inspected via `ffprobe` and `mkvmerge -i` across Season 1 (`S01E001`, `S01E004`, `S01E009`) and Season 2 (`S02E001`, `S02E005`):

- **Video:** H.264 High@L4.0, `1920x1080`, progressive, `24000/1001` fps (`23.976` fps), `yuv420p`, `bt709` color primaries/transfer/matrix, TV range.
- **Audio:** E-AC-3 (Season 1) or AAC (Season 2).
- **Subtitles & Attachments:** 10 to 15 SubStationAlpha (ASS) subtitle tracks, 13 to 15 embedded TTF/OTF font attachments, and Matroska chapters.
- **Borders:** No black letterbox or replicated edge bars; the studio applied the shake over an overscanned composited canvas before cropping to `1920x1080`.

## 2. Mathematical Characteristics of the Studio Fake Shake

Measured frame-by-frame using 4x4 tiled sub-pixel phase correlation + RANSAC similarity transform (`dx`, `dy`, `dtheta`, `scale`) and direct frame-to-anchor registration:

1. **Pure 2D Translation (No Shake Rotation or Scale):**
   - On static dialogue shots (`S01E001 @ 00:15:00`), frame-to-frame rotation is `0.000 ± 0.002 deg` and scale is `1.00000 ± 0.00003`.
   - When scale is non-1.0 (e.g., `S02E001 @ 00:05:00`, `scale = 1.0006/frame`), it is a smooth, intentional camera push-in/zoom-out (`4.8%` over 87 frames), not shake.
   - Estimating scale alongside translation is still critical during analysis because radial zoom vectors on outer tiles otherwise bias pure-translation estimators.

2. **Two-Band Temporal Structure (24fps on 1s):**
   - Even when character animation runs on 3s (8fps, visible as periodic MAD jumps every 3rd frame), the fake camera shake moves the entire frame on **every single frame (23.976fps, 94-100% of frames)**.
   - **High-frequency micro-jitter (`2-12 Hz`):** Per-frame step RMS is `0.21-0.37 px/frame`, with single-frame reversals of `±0.4` to `±0.7 px`.
   - **Low-frequency drift/sway (`0.2-1.5 Hz`):** Cumulative trajectory wanders smoothly by `1.7-4.5 px` peak-to-peak over 2-4 seconds, often leaving a `1.0-3.0 px` net displacement by the time a static shot cuts.

3. **Identical Shake Superimposed on Intentional Pans:**
   - Linearly detrending clean camera pans reveals the exact same shake signature riding on top of the pan:
     - `S01E001 @ 00:08:00` Shot 31 (`+71.3, -36.5 px` pan): detrended span `2.80 px`, RMS `0.74 px`.
     - `S01E001 @ 00:08:00` Shot 32 (`-46.3, -35.4 px` pan): detrended span `2.44 px`, RMS `0.68 px`.
     - `S01E009 @ 00:10:00` Shot 01 (`-312.8, +246.5 px` pan): detrended span `2.96 px`, RMS `0.87 px`.
     - `S02E001 @ 00:10:00` Shot 08 (`-57.5, +2.4 px` pan): detrended span `3.71 px`, RMS `1.06 px`.
   - Thus, the studio fake shake has a consistent peak-to-peak envelope of roughly `2.0-5.0 px` (`±1.0` to `±2.5 px` around the true camera path) in both static and panning shots across both seasons.

## 3. Root Causes of Failure in `deshake_v2.py` (`stabilizer/`)

1. **Broken Static-Shot Classification:** `solver.py` required `net_travel <= 1.8 px` to lock a static shot. Because the `0.2-0.5 Hz` fake sway routinely ends `1.8-3.0 px` from frame 0, nearly all static shots were misclassified as pans.
2. **Smoothing Window Too Narrow:** `smooth_trajectory(window_radius=5)` (sigma = 2.5 frames = 0.10s, cutoff ~1.6 Hz) removed only high-frequency jitter while passing 100% of the `0.2-1.5 Hz` handheld sway straight through.
3. **Sparse Laplacian Optical Flow Drift:** `goodFeaturesToTrack` + `calcOpticalFlowPyrLK` on outer-border Laplacian edges drifts on low-texture anime backgrounds, gets pulled by character motion on 3s, and ignores zoom/scale fields.
4. **No Direct Anchor Alignment on Static Shots:** Pure frame-to-frame integration accumulates sub-pixel estimation error over long shots.
5. **Fragile Shot-Cut Detection:** Relying only on optical-flow step magnitude (`>22px`) misses cuts between similar frames and false-triggers on fast pans.
