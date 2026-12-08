# Clevatess Camera Shake Analyzer & Stabilizer

Analyzes and removes the post-processing fake camera shake effect in *Clevatess* episodes while preserving intentional camera pans, tilts, zooms, audio tracks, subtitle tracks, font attachments, chapters, and BT.709 color metadata.

## How It Works

1. **Pass 1 (Frame-by-Frame Motion Analysis):**
   - Divides each `1920x1080` frame into a 4x4 grid of tiles and computes sub-pixel phase correlation + RANSAC similarity transforms (`dx`, `dy`, `dtheta`, `scale`) so foreground character animation is rejected as outliers and intentional zooms do not bias translation.
   - Refines pure-translation estimates with iteratively reweighted Gauss-Newton gradient alignment (`0.037 px` RMS accuracy under 33% foreground occlusion).
   - Performs direct frame-to-anchor registration on static shots to eliminate cumulative drift.
   - Detects shot cuts using histogram correlation combined with registration inliers and response.
   - Writes a per-episode frame-by-frame `.analysis.json` report documenting raw motion, shot classifications, and applied shifts.

2. **Trajectory Solver:**
   - **Static holds:** Locked to the shot's median position, removing both high-frequency (`2-12 Hz`) micro-jitter and low-frequency (`0.2-1.5 Hz`) wander.
   - **Intentional pans & zooms:** Smoothed with an $O(N)$ banded Whittaker-Henderson 2nd-difference solver (zero penalty on constant-velocity pans) with soft shift clamping (`±5.5 px`) so full pans stay intact and smooth.
   - Computes the minimal uniform safe crop scale (`1.004x - 1.016x`) to eliminate border artifacts.

3. **Pass 2 & 3 (Warp, Encode, Lossless Remux):**
   - Applies sub-pixel Lanczos4 warping, encodes with `hevc_nvenc` (or `libx265` fallback) preserving `bt709` TV-range VUI metadata, and remuxes all original audio, ASS subtitles, font attachments, and chapters via `mkvmerge`.

## Usage

Process all episodes under `work/raw` into `work/deshake` (resumable; skips existing outputs):

```bash
uv run python deshake.py work/raw
```

Or via the installed CLI entry point:

```bash
uv run clev work/raw --output-dir work/deshake
```

Test on a 10-second sample clip:

```bash
uv run python deshake.py "work/raw/Season 1/S01E001 - The Lord of Dark Beasts.mkv" --sample 10 --offset 00:15:00
```

Generate frame-by-frame analysis JSON reports only (no video rendering):

```bash
uv run python deshake.py work/raw --analyze-only
```

Verify before-vs-after stabilization metrics on any pair of MKVs:

```bash
uv run python verify_stabilization.py "<source.mkv>" "<stabilized.mkv>" --sample 10 --offset 00:15:00
```

## Verification Metrics

Measured on rendered HEVC MKV outputs (`1920x1080`, `24000/1001` fps, exact stream/attachment/BT.709 parity):

| Test Clip | Shot Type | Raw Span / Net | Stabilized Span / Net | Step RMS (Before -> After) | Accel RMS (Before -> After) |
| --- | --- | --- | --- | --- | --- |
| `S01E001 @ 00:15:00` (Shot 00, 95f) | Static | `2.92 x 1.63 px` | `0.05 x 0.05 px` | `0.349 -> 0.018 px` (-94.8%) | `0.597 -> 0.030 px` (-95.0%) |
| `S01E001 @ 00:15:00` (Shot 01, 88f) | Static | `3.55 x 2.15 px` | `0.05 x 0.05 px` | `0.343 -> 0.016 px` (-95.3%) | `0.555 -> 0.026 px` (-95.3%) |
| `S01E001 @ 00:15:00` (Shot 02, 58f) | Static | `1.77 x 2.02 px` | `0.06 x 0.06 px` | `0.324 -> 0.025 px` (-92.3%) | `0.528 -> 0.042 px` (-92.0%) |
| `S01E009 @ 00:10:00` (Shot 01, 109f) | Diagonal Pan | `400.48 px` net | `403.39 px` net (100% pan) | `3.726 -> 3.735 px` | `0.620 -> 0.039 px` (-93.7%) |
| `S02E001 @ 00:05:00` (Shot 01, 105f) | Diagonal Pan | `320.20 px` net | `328.57 px` net (100% pan) | `3.109 -> 3.170 px` | `0.650 -> 0.282 px` (-56.6%) |

See [docs/shake_analysis.md](docs/shake_analysis.md) for the full signal analysis report and [checklist/](checklist/) for the completed implementation checklists.
