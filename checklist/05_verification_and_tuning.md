# 05 - Verification and Tuning

Validate stabilization quality quantitatively and visually across diverse scenes and episodes, then verify end-to-end pipeline readiness.

- [x] Build a verification script that measures before-vs-after residual jitter (RMS, P95, max shift) and pan trajectory correlation on rendered output videos
- [x] Run end-to-end sample stabilization and verification on static dialogue, slow pan, fast pan, and action segments from Season 1 and Season 2
- [x] Visually inspect extracted before/after comparison frames and edge crops to confirm zero border glitches, crisp linework, and no broken pans
- [x] Verify remuxed output MKVs with `ffprobe`/`mkvmerge -i` for exact stream parity (audio, subtitles, attachments, chapters, frame count, duration, bt709 color metadata)
- [x] Tune parameters based on quantitative and visual results until shake is effectively removed while pans remain intact
- [x] Document usage and final verification metrics in `README.md`
