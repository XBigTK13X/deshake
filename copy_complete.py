import argparse
import os
import re
import shutil
import sys

FILENAMES_PATH = "filenames.txt"
SOURCE_ROOT = os.path.join("work", "deshake")
DEST_ROOT = os.path.join("work", "complete")
EPISODE_PATTERN = re.compile(r"(S\d+E\d+)")


def extract_episode_code(filename):
    match = EPISODE_PATTERN.search(filename)
    if match is None:
        raise ValueError(f"Could not extract episode code from: {filename}")
    return match.group(1)


def collect_source_files(source_root):
    source_map = {}
    for current_dir, _dirnames, filenames in os.walk(source_root):
        for filename in sorted(filenames):
            if not filename.endswith(".mkv"):
                continue
            episode_code = extract_episode_code(filename)
            full_path = os.path.join(current_dir, filename)
            if episode_code in source_map:
                raise ValueError(
                    f"Duplicate source file for {episode_code}: "
                    f"{source_map[episode_code]} and {full_path}"
                )
            source_map[episode_code] = full_path
    return source_map


def load_target_paths(filenames_path):
    target_paths = []
    with open(filenames_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            cleaned = raw_line.strip()
            if cleaned:
                target_paths.append(cleaned)
    return target_paths


def build_copy_plan(target_paths, source_map, dest_root):
    copy_plan = []
    matched_codes = set()
    for target_rel_path in target_paths:
        target_name = os.path.basename(target_rel_path)
        episode_code = extract_episode_code(target_name)
        if episode_code not in source_map:
            raise FileNotFoundError(
                f"No source .mkv found for {episode_code} ({target_rel_path})"
            )
        source_path = source_map[episode_code]
        dest_path = os.path.join(dest_root, target_rel_path)
        copy_plan.append((source_path, dest_path))
        matched_codes.add(episode_code)

    unmatched_codes = sorted(set(source_map.keys()) - matched_codes)
    if unmatched_codes:
        raise ValueError(f"Unmatched source files in {SOURCE_ROOT}: {unmatched_codes}")

    return copy_plan


def execute_copy_plan(copy_plan, dry_run):
    total_count = len(copy_plan)
    for index, (source_path, dest_path) in enumerate(copy_plan, start=1):
        if dry_run:
            print(f"[DRY RUN] {index}/{total_count}: {source_path} -> {dest_path}")
        else:
            dest_dir = os.path.dirname(dest_path)
            os.makedirs(dest_dir, exist_ok=True)
            print(f"{index}/{total_count}: Copying {source_path} -> {dest_path}")
            shutil.copy2(source_path, dest_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Copy deshake MKV files to work/complete using names from filenames.txt."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned copies without creating directories or copying files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source_map = collect_source_files(SOURCE_ROOT)
    target_paths = load_target_paths(FILENAMES_PATH)
    copy_plan = build_copy_plan(target_paths, source_map, DEST_ROOT)
    execute_copy_plan(copy_plan, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
