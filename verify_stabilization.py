#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import numpy as np
from stabilizer.analysis import build_motion_table
from stabilizer.ffmpeg_io import probe_video_info
from stabilizer.solver import build_shot_trajectory, group_shots


def measure_video_metrics(video_path, sample_seconds=None, sample_offset="00:00:00"):
    width, height, _, fps, total_frames = probe_video_info(video_path)
    if sample_seconds:
        total_frames = int(round(sample_seconds * fps))

    motion_table = build_motion_table(
        video_path,
        width,
        height,
        total_frames,
        sample_seconds=sample_seconds,
        sample_offset=sample_offset,
    )
    shots = group_shots(motion_table)
    shot_metrics = []
    for shot_indices in shots:
        if len(shot_indices) < 8:
            continue
        traj_x, traj_y, _, cum_scale, used_anchor = build_shot_trajectory(
            motion_table, shot_indices
        )
        step_dx = np.diff(traj_x)
        step_dy = np.diff(traj_y)
        acc_x = np.diff(traj_x, 2)
        acc_y = np.diff(traj_y, 2)
        shot_metrics.append(
            {
                "start": int(shot_indices[0]),
                "frames": len(shot_indices),
                "anchored": used_anchor,
                "span_x": float(np.ptp(traj_x)),
                "span_y": float(np.ptp(traj_y)),
                "net_disp": float(np.hypot(traj_x[-1] - traj_x[0], traj_y[-1] - traj_y[0])),
                "step_rms": float(np.sqrt(np.mean(step_dx ** 2 + step_dy ** 2))),
                "step_p95": float(np.percentile(np.hypot(step_dx, step_dy), 95)),
                "accel_rms": float(np.sqrt(np.mean(acc_x ** 2 + acc_y ** 2))),
                "cum_scale": float(cum_scale),
            }
        )
    return len(motion_table), shot_metrics


def probe_stream_summary(mkv_path):
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,color_space,color_primaries,color_transfer,color_range",
        "-of",
        "json",
        mkv_path,
    ]
    data = json.loads(subprocess.check_output(probe_cmd, text=True))
    counts = {}
    video_info = {}
    for stream in data.get("streams", []):
        ctype = stream.get("codec_type", "unknown")
        counts[ctype] = counts.get(ctype, 0) + 1
        if ctype == "video" and not video_info:
            video_info = stream
    return counts, video_info


def verify_pair(source_path, stabilized_path, sample_seconds=None, sample_offset="00:00:00"):
    print(f"\n=== Verifying {os.path.basename(stabilized_path)} ===")
    src_counts, src_vid = probe_stream_summary(source_path)
    out_counts, out_vid = probe_stream_summary(stabilized_path)
    print(f"  Streams src={src_counts} vs out={out_counts}")
    print(
        f"  Color out: space={out_vid.get('color_space')} primaries={out_vid.get('color_primaries')} "
        f"trc={out_vid.get('color_transfer')} range={out_vid.get('color_range')}"
    )

    src_frames, src_shots = measure_video_metrics(
        source_path, sample_seconds=sample_seconds, sample_offset=sample_offset
    )
    out_frames, out_shots = measure_video_metrics(stabilized_path)
    print(f"  Frame count: src={src_frames} vs out={out_frames}")

    print("  BEFORE (source):")
    for idx, item in enumerate(src_shots):
        print(
            f"    Shot {idx:02d} [f{item['start']:03d}+{item['frames']:3d}f]: "
            f"span=({item['span_x']:6.2f},{item['span_y']:6.2f}) net={item['net_disp']:6.2f}px "
            f"step_rms={item['step_rms']:.3f} p95={item['step_p95']:.3f} accel_rms={item['accel_rms']:.3f}"
        )

    print("  AFTER (stabilized):")
    for idx, item in enumerate(out_shots):
        print(
            f"    Shot {idx:02d} [f{item['start']:03d}+{item['frames']:3d}f]: "
            f"span=({item['span_x']:6.2f},{item['span_y']:6.2f}) net={item['net_disp']:6.2f}px "
            f"step_rms={item['step_rms']:.3f} p95={item['step_p95']:.3f} accel_rms={item['accel_rms']:.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Verify stabilization quality before vs after.")
    parser.add_argument("source_path", help="Original source MKV")
    parser.add_argument("stabilized_path", help="Stabilized output MKV")
    parser.add_argument("--sample", type=int, default=None, help="Sample seconds if stabilized is a clip")
    parser.add_argument("--offset", default="00:00:00", help="Sample offset in source MKV")
    args = parser.parse_args()

    verify_pair(
        args.source_path,
        args.stabilized_path,
        sample_seconds=args.sample,
        sample_offset=args.offset,
    )


if __name__ == "__main__":
    main()
