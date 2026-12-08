import argparse
import os
from stabilizer.ffmpeg_io import check_nvenc_available
from stabilizer.pipeline import stabilize_single_file


def discover_mkv_files(input_path):
    abs_input = os.path.abspath(input_path)
    if os.path.isfile(abs_input):
        return [(os.path.dirname(abs_input), os.path.basename(abs_input))], os.path.dirname(abs_input)

    mkv_files = []
    for root, dirs, files in os.walk(abs_input):
        dirs.sort()
        for filename in sorted(files):
            if filename.lower().endswith(".mkv"):
                mkv_files.append((root, filename))
    return mkv_files, abs_input


def stabilize_videos(
    input_path,
    output_dir=None,
    sample_seconds=None,
    sample_offset="00:02:00",
    denoise_grain=False,
    analyze_only=False,
    overwrite=False,
):
    mkv_files, base_input_dir = discover_mkv_files(input_path)
    if not mkv_files:
        print(f"No MKV files found under {input_path}")
        return

    if output_dir is None:
        parent_dir = os.path.dirname(base_input_dir)
        resolved_output_dir = os.path.join(parent_dir, "deshake")
    else:
        resolved_output_dir = os.path.abspath(output_dir)

    if sample_seconds:
        mkv_files = [mkv_files[0]]

    use_nvenc = False if analyze_only else check_nvenc_available()
    total_files = len(mkv_files)

    for index, (root, filename) in enumerate(mkv_files, start=1):
        source_file = os.path.join(root, filename)
        rel_dir = os.path.relpath(root, base_input_dir)
        target_dir = os.path.normpath(os.path.join(resolved_output_dir, rel_dir))
        os.makedirs(target_dir, exist_ok=True)

        out_name = f"SAMPLE_{filename}" if sample_seconds else filename
        target_file = os.path.join(target_dir, out_name)

        if not analyze_only and not overwrite and os.path.isfile(target_file) and os.path.getsize(target_file) > 0:
            print(f"[{index}/{total_files}] Skipping existing {out_name}")
            continue

        print(f"[{index}/{total_files}] {out_name}")
        stabilize_single_file(
            source_file,
            target_file,
            sample_seconds=sample_seconds,
            sample_offset=sample_offset,
            denoise_grain=denoise_grain,
            analyze_only=analyze_only,
            write_report=True,
            use_nvenc=use_nvenc,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Clevatess fake camera shake analyzer and pan-preserving stabilizer."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default=os.path.join("work", "raw"),
        help="Input MKV file or directory containing MKV files (default: work/raw)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for stabilized MKVs and analysis JSONs (default: <input_parent>/deshake)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Process only N seconds of the first file to verify",
    )
    parser.add_argument(
        "--offset",
        default="00:02:00",
        help="Start timestamp for --sample (default: 00:02:00)",
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Enable light temporal grain smoothing during encode",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Run Pass 1 analysis and write frame-by-frame JSON report without rendering",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing stabilized output files",
    )
    args = parser.parse_args()

    stabilize_videos(
        args.input_path,
        output_dir=args.output_dir,
        sample_seconds=args.sample,
        sample_offset=args.offset,
        denoise_grain=args.denoise,
        analyze_only=args.analyze_only,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
