# 04 - Rendering, Remuxing, and Batch CLI

Implement the production pipeline to stabilize videos, preserve all original streams/metadata, and organize input and output directories cleanly.

- [x] Implement high-precision sub-pixel frame warping (Lanczos4/cubic, proper bt709 color handling, exact transform application matching solver output)
- [x] Configure high-quality video encoding (`hevc_nvenc` with proper bt709 color tags, plus clean CPU fallback if needed) without unnecessary destructive filtering
- [x] Implement lossless remuxing via `mkvmerge` preserving all audio streams, subtitle tracks, font attachments, chapters, track names, and default/forced flags
- [x] Build a clean CLI tool (`clev` / `deshake.py`) supporting single-file, sample-clip, analysis-only (frame-by-frame documentation), and full batch directory processing
- [x] Ensure input episodes remain intact in their source directory and stabilized outputs are written to a mirrored output directory (e.g. `work/deshake/Season 1/...`), with `X/N` progress logging for episodes and frames
- [x] Support resumable batch runs (skip already completed valid outputs unless `--overwrite` is passed)
