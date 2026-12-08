import os
import sys
import cv2
import numpy as np
from stabilizer.ffmpeg_io import (
    check_nvenc_available,
    open_hevc_encoder,
    open_raw_decoder,
    remux_streams,
)


def apply_frame_transform(frame, shift_x, shift_y, crop_scale=1.006):
    if crop_scale == 1.0 and abs(shift_x) < 0.005 and abs(shift_y) < 0.005:
        return frame

    height, width = frame.shape[:2]
    center_x = width * 0.5
    center_y = height * 0.5
    tx = shift_x * crop_scale + center_x * (1.0 - crop_scale)
    ty = shift_y * crop_scale + center_y * (1.0 - crop_scale)
    transform_matrix = np.float32([[crop_scale, 0.0, tx], [0.0, crop_scale, ty]])
    return cv2.warpAffine(
        frame,
        transform_matrix,
        (width, height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )


def render_stabilized_video(
    input_path,
    output_path,
    corrections,
    width,
    height,
    fps_str,
    sample_seconds=None,
    sample_offset="00:02:00",
    denoise_grain=False,
    crop_scale=1.008,
    use_nvenc=None,
):
    total_frames = len(corrections)
    frame_bytes = width * height * 3
    standalone_video_path = f"{output_path}.video.hevc"

    if use_nvenc is None:
        use_nvenc = check_nvenc_available()

    decoder = open_raw_decoder(
        input_path,
        pix_fmt="bgr24",
        sample_seconds=sample_seconds,
        sample_offset=sample_offset,
    )
    encoder = open_hevc_encoder(
        standalone_video_path,
        width,
        height,
        fps_str,
        denoise_grain=denoise_grain,
        use_nvenc=use_nvenc,
    )
    frame_index = 0

    try:
        while True:
            raw_frame = decoder.stdout.read(frame_bytes)
            if len(raw_frame) < frame_bytes or frame_index >= total_frames:
                break

            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width, 3))
            corr = corrections[frame_index]
            out_frame = apply_frame_transform(
                frame,
                corr["shift_x"],
                corr["shift_y"],
                crop_scale=crop_scale,
            )

            encoder.stdin.write(out_frame.tobytes())
            frame_index += 1

            if frame_index % 48 == 0 or frame_index == total_frames:
                percent = min(100.0, (frame_index / max(1, total_frames)) * 100.0)
                sys.stdout.write(
                    f"\r  Pass 2 (Rendering): {frame_index}/{total_frames} ({percent:.1f}%)"
                )
                sys.stdout.flush()
    finally:
        decoder.stdout.close()
        encoder.stdin.close()
        decoder_err = decoder.stderr.read().decode(errors="replace")
        encoder_err = encoder.stderr.read().decode(errors="replace")
        decoder.wait()
        encoder.wait()
        print()

    if decoder.returncode != 0:
        if os.path.exists(standalone_video_path):
            os.remove(standalone_video_path)
        raise RuntimeError(f"Render decoder error: {decoder_err.strip()}")
    if encoder.returncode != 0:
        if os.path.exists(standalone_video_path):
            os.remove(standalone_video_path)
        raise RuntimeError(f"Render encoder error: {encoder_err.strip()}")

    try:
        sys.stdout.write(f"  Pass 3 (Remuxing): {os.path.basename(output_path)}...")
        sys.stdout.flush()
        remux_streams(
            input_path,
            standalone_video_path,
            output_path,
            fps_str,
            sample_seconds=sample_seconds,
            sample_offset=sample_offset,
        )
        print(" done")
    finally:
        if os.path.exists(standalone_video_path):
            os.remove(standalone_video_path)
