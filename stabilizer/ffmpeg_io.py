import json
import os
import subprocess


def probe_video_info(file_path):
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames:stream_tags=NUMBER_OF_FRAMES:format=duration",
        "-of",
        "json",
        file_path,
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    fps_str = stream["r_frame_rate"]
    duration = float(data.get("format", {}).get("duration", 0.0))
    num_str, den_str = fps_str.split("/")
    fps = float(num_str) / float(den_str)

    nb_frames_str = str(stream.get("nb_frames", ""))
    tag_frames_str = str(stream.get("tags", {}).get("NUMBER_OF_FRAMES", ""))
    if nb_frames_str.isdigit():
        total_frames = int(nb_frames_str)
    elif tag_frames_str.isdigit():
        total_frames = int(tag_frames_str)
    else:
        total_frames = int(round(duration * fps))

    return width, height, fps_str, fps, total_frames


def check_nvenc_available():
    test_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1",
        "-c:v",
        "hevc_nvenc",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(test_cmd, capture_output=True)
    return result.returncode == 0


def open_raw_decoder(
    input_path,
    pix_fmt,
    sample_seconds=None,
    sample_offset="00:02:00",
    use_cuda=True,
):
    decode_cmd = [
        "ffmpeg",
        "-nostats",
        "-loglevel",
        "error",
    ]
    if use_cuda:
        decode_cmd.extend(["-hwaccel", "cuda"])
    if sample_seconds:
        decode_cmd.extend(["-ss", str(sample_offset), "-t", str(sample_seconds)])
    decode_cmd.extend(
        [
            "-i",
            input_path,
            "-map",
            "0:v:0",
            "-vf",
            "scale=in_color_matrix=bt709:in_range=tv",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ]
    )
    return subprocess.Popen(decode_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def open_hevc_encoder(
    output_video_path,
    width,
    height,
    fps_str,
    denoise_grain=False,
    use_nvenc=True,
):
    encode_cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        fps_str,
        "-i",
        "-",
    ]

    filter_chain = ["scale=out_color_matrix=bt709:out_range=tv"]
    if denoise_grain:
        filter_chain.append("hqdn3d=1.0:1.0:2.0:2.0")
    encode_cmd.extend(["-vf", ",".join(filter_chain)])

    color_flags = [
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-bsf:v",
        "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
    ]

    if use_nvenc:
        encode_cmd.extend(
            [
                "-c:v",
                "hevc_nvenc",
                "-rc",
                "constqp",
                "-qp",
                "16",
                "-preset",
                "p7",
                "-pix_fmt",
                "p010le",
            ]
            + color_flags
            + ["-f", "hevc", output_video_path]
        )
    else:
        encode_cmd.extend(
            [
                "-c:v",
                "libx265",
                "-crf",
                "16",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p10le",
            ]
            + color_flags
            + ["-f", "hevc", output_video_path]
        )

    return subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def remux_streams(
    input_path,
    standalone_video_path,
    output_path,
    fps_str,
    sample_seconds=None,
    sample_offset="00:02:00",
):
    temp_streams_path = f"{output_path}.streams.mkv"
    try:
        if sample_seconds:
            slice_cmd = [
                "ffmpeg",
                "-y",
                "-nostats",
                "-loglevel",
                "error",
                "-ss",
                str(sample_offset),
                "-t",
                str(sample_seconds),
                "-i",
                input_path,
                "-vn",
                "-map",
                "0",
                "-c",
                "copy",
                temp_streams_path,
            ]
            subprocess.run(slice_cmd, check=True)
            streams_source = temp_streams_path
        else:
            streams_source = input_path

        remux_cmd = [
            "mkvmerge",
            "-q",
            "-o",
            output_path,
            "--default-duration",
            f"0:{fps_str}fps",
            standalone_video_path,
            "--no-video",
            streams_source,
        ]
        subprocess.run(remux_cmd, check=True)
    finally:
        if os.path.exists(temp_streams_path):
            os.remove(temp_streams_path)
