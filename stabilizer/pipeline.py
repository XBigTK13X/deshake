import json
import os
import numpy as np
from stabilizer.analysis import build_motion_table
from stabilizer.ffmpeg_io import probe_video_info
from stabilizer.renderer import render_stabilized_video
from stabilizer.solver import (
    build_shot_trajectory,
    compute_corrections_from_table,
    compute_safe_crop_scale,
    group_shots,
)


def build_analysis_report(input_path, motion_table, corrections, crop_scale):
    shots = group_shots(motion_table)
    shot_summaries = []
    static_shots = 0
    pan_shots = 0

    for shot_indices in shots:
        shot_len = len(shot_indices)
        first_idx = shot_indices[0]
        last_idx = shot_indices[-1]
        is_still = bool(corrections[first_idx]["is_still"])
        used_anchor = bool(corrections[first_idx]["used_anchor"])
        if is_still:
            static_shots += 1
        else:
            pan_shots += 1

        traj_x, traj_y, _, cum_scale, _ = build_shot_trajectory(motion_table, shot_indices)
        corr_x = np.array([corrections[idx]["shift_x"] for idx in shot_indices], dtype=np.float64)
        corr_y = np.array([corrections[idx]["shift_y"] for idx in shot_indices], dtype=np.float64)

        shot_summaries.append(
            {
                "shot_id": int(motion_table[first_idx]["shot_id"]),
                "start_frame": int(first_idx),
                "end_frame": int(last_idx),
                "frame_count": int(shot_len),
                "mode": "static" if is_still else "pan_or_zoom",
                "used_anchor": used_anchor,
                "cum_scale": round(float(cum_scale), 5),
                "raw_span_x": round(float(np.ptp(traj_x)), 3),
                "raw_span_y": round(float(np.ptp(traj_y)), 3),
                "raw_net_x": round(float(traj_x[-1] - traj_x[0]), 3),
                "raw_net_y": round(float(traj_y[-1] - traj_y[0]), 3),
                "max_corr_x": round(float(np.max(np.abs(corr_x))), 3),
                "max_corr_y": round(float(np.max(np.abs(corr_y))), 3),
            }
        )

    frame_records = []
    for idx in range(len(corrections)):
        mt_item = motion_table[idx]
        corr_item = corrections[idx]
        frame_records.append(
            {
                "frame": int(mt_item["frame"]),
                "shot_id": int(mt_item["shot_id"]),
                "is_cut": bool(mt_item["is_cut"]),
                "raw_dx": round(float(mt_item["dx"]), 4),
                "raw_dy": round(float(mt_item["dy"]), 4),
                "dtheta": round(float(mt_item["dtheta"]), 4),
                "scale": round(float(mt_item["scale"]), 6),
                "confidence": round(float(mt_item["confidence"]), 4),
                "anchor_x": None if mt_item["anchor_x"] is None else round(float(mt_item["anchor_x"]), 4),
                "anchor_y": None if mt_item["anchor_y"] is None else round(float(mt_item["anchor_y"]), 4),
                "is_still": bool(corr_item["is_still"]),
                "applied_shift_x": round(float(corr_item["shift_x"]), 4),
                "applied_shift_y": round(float(corr_item["shift_y"]), 4),
            }
        )

    still_frames = sum(1 for item in corrections if item["is_still"])
    anchored_frames = sum(1 for item in corrections if item["used_anchor"])
    max_shift = max(
        (float(np.hypot(item["shift_x"], item["shift_y"])) for item in corrections),
        default=0.0,
    )

    return {
        "source": os.path.basename(input_path),
        "summary": {
            "total_frames": len(corrections),
            "total_shots": len(shots),
            "static_shots": static_shots,
            "pan_or_zoom_shots": pan_shots,
            "still_frames": still_frames,
            "anchored_frames": anchored_frames,
            "crop_scale": round(float(crop_scale), 5),
            "max_correction_px": round(max_shift, 3),
        },
        "shots": shot_summaries,
        "frames": frame_records,
    }


def write_analysis_report(report_path, report_data):
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report_data, report_file, indent=2)


def stabilize_single_file(
    input_path,
    output_path,
    sample_seconds=None,
    sample_offset="00:02:00",
    denoise_grain=False,
    analyze_only=False,
    write_report=True,
    use_nvenc=None,
):
    width, height, fps_str, fps, total_frames = probe_video_info(input_path)
    if sample_seconds:
        total_frames = int(round(sample_seconds * fps))

    motion_table = build_motion_table(
        input_path,
        width,
        height,
        total_frames,
        sample_seconds=sample_seconds,
        sample_offset=sample_offset,
    )
    corrections = compute_corrections_from_table(motion_table)
    crop_scale = compute_safe_crop_scale(corrections, width, height)

    still_count = sum(1 for item in corrections if item["is_still"])
    smoothed_count = sum(
        1
        for item in corrections
        if not item["is_still"]
        and (abs(item["shift_x"]) >= 0.02 or abs(item["shift_y"]) >= 0.02)
    )
    print(
        f"  Summary: {still_count}/{len(corrections)} static locked, "
        f"{smoothed_count} pan frames smoothed, crop_scale={crop_scale:.4f}"
    )

    report_data = build_analysis_report(input_path, motion_table, corrections, crop_scale)
    if write_report or analyze_only:
        report_path = f"{output_path}.analysis.json"
        write_analysis_report(report_path, report_data)

    if not analyze_only:
        render_stabilized_video(
            input_path,
            output_path,
            corrections,
            width,
            height,
            fps_str,
            sample_seconds=sample_seconds,
            sample_offset=sample_offset,
            denoise_grain=denoise_grain,
            crop_scale=crop_scale,
            use_nvenc=use_nvenc,
        )

    return report_data
