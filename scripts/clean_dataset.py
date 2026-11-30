#!/usr/bin/env python3
"""
Create a new LeRobot dataset with selected failed episodes removed.

Examples (run from the project root, inside the LeRobot environment):

    # Preview only
    python scripts/clean_dataset.py \
        --dataset datasets/so101-one-red-cube \
        --failed 2 5 8 13 \
        --dry-run

    # Create a cleaned copy (original is untouched)
    python scripts/clean_dataset.py \
        --dataset datasets/so101-one-red-cube \
        --failed 2 5 8 13

    # Choose a custom output directory
    python scripts/clean_dataset.py \
        --dataset datasets/so101-one-red-cube \
        --failed 2 5 8 13 \
        --output datasets/so101-one-red-cube-curated

    # Read failed episode numbers from a text file (comma/space/newline separated)
    python scripts/clean_dataset.py \
        --dataset datasets/so101-one-red-cube \
        --failed-file episode_reviews/so101-one-red-cube/failed_episodes.txt

This script delegates the actual edit to LeRobot's `lerobot-edit-dataset`
delete_episodes operation. That operation rebuilds the dataset's data,
episode metadata and video metadata together, including both camera streams.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove failed episodes from a LeRobot dataset into a new dataset."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the source LeRobot dataset directory (the folder containing meta/, data/, videos/).",
    )
    parser.add_argument(
        "--failed",
        nargs="+",
        type=int,
        help="Failed zero-based episode indices, e.g. --failed 2 5 8.",
    )
    parser.add_argument(
        "--failed-file",
        help="Text file containing failed indices separated by spaces, commas, or newlines.",
    )
    parser.add_argument(
        "--output",
        help="Output dataset directory. Default: sibling folder named <dataset>-clean.",
    )
    parser.add_argument(
        "--repo-id",
        help="Input LeRobot repo ID. Default: local/<source-folder-name>.",
    )
    parser.add_argument(
        "--new-repo-id",
        help="Output LeRobot repo ID. Default: local/<output-folder-name>.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and preview the operation without creating a dataset.",
    )
    return parser.parse_args()


def read_failed_file(path: Path) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(f"Failed-episodes file not found: {path}")
    content = path.read_text(encoding="utf-8")
    tokens = [x for x in re.split(r"[\s,;]+", content.strip()) if x]
    try:
        return [int(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(
            f"Could not parse {path}. Use only integer episode indices separated "
            "by spaces, commas, semicolons, or newlines."
        ) from exc


def load_dataset_meta(root: Path) -> tuple[dict, list[dict]]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot metadata file: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "Could not import LeRobot. Activate the environment where "
            "`lerobot-edit-dataset` is installed."
        ) from exc

    repo_id = f"local/{root.name}"
    dataset = LeRobotDataset(repo_id=repo_id, root=str(root))
    episodes = list(dataset.meta.episodes)
    return info, episodes


def main() -> int:
    args = parse_args()

    if shutil.which("lerobot-edit-dataset") is None:
        raise RuntimeError(
            "`lerobot-edit-dataset` was not found. Activate your LeRobot environment first."
        )

    source = Path(args.dataset).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {source}")

    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else source.with_name(source.name + "-clean")
    )

    if source == output:
        raise ValueError("Output directory must differ from the source dataset.")
    if source in output.parents:
        raise ValueError(
            "Output directory cannot be inside the source dataset directory."
        )

    if args.failed is not None and args.failed_file:
        raise ValueError("Use either --failed or --failed-file, not both.")
    if args.failed is None and not args.failed_file:
        raise ValueError("Provide failed episode indices using --failed or --failed-file.")

    failed = (
        list(args.failed)
        if args.failed is not None
        else read_failed_file(Path(args.failed_file).expanduser())
    )

    if not failed:
        raise ValueError("No failed episode indices were supplied.")
    if any(index < 0 for index in failed):
        raise ValueError("Episode indices must be zero or greater.")
    if len(failed) != len(set(failed)):
        duplicates = sorted({x for x in failed if failed.count(x) > 1})
        raise ValueError(f"Duplicate failed episode indices: {duplicates}")

    info, episodes = load_dataset_meta(source)
    total_episodes = len(episodes)
    valid_indices = {int(row["episode_index"]) for row in episodes}
    invalid = sorted(set(failed) - valid_indices)
    if invalid:
        raise ValueError(
            f"Invalid episode indices: {invalid}. Valid indices are "
            f"{min(valid_indices)} through {max(valid_indices)}."
        )
    if len(failed) >= total_episodes:
        raise ValueError("Cannot remove every episode from the dataset.")

    failed = sorted(failed)
    kept = total_episodes - len(failed)
    total_frames = int(info.get("total_frames", 0))
    removed_frames = sum(
        int(row["length"]) for row in episodes
        if int(row["episode_index"]) in set(failed)
    )
    expected_frames = total_frames - removed_frames

    repo_id = args.repo_id or f"local/{source.name}"
    new_repo_id = args.new_repo_id or f"local/{output.name}"

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}\n"
            "Choose another --output path or move the existing output first. "
            "The script will not overwrite a previous cleaned dataset."
        )

    print("\nDATASET CLEANUP PLAN")
    print(f"Source:             {source}")
    print(f"Output:             {output}")
    print(f"Input repo ID:      {repo_id}")
    print(f"Output repo ID:     {new_repo_id}")
    print(f"Original episodes:  {total_episodes}")
    print(f"Failed episodes:    {failed}")
    print(f"Episodes retained:  {kept}")
    print(f"Original frames:    {total_frames}")
    print(f"Frames to remove:   {removed_frames}")
    print(f"Expected frames:    {expected_frames}")
    print("Camera streams:     all dataset video features (including front and wrist)")

    if args.dry_run:
        print("\nDRY RUN: no files were created or modified.")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "lerobot-edit-dataset",
        "--repo_id", repo_id,
        "--root", str(source),
        "--new_repo_id", new_repo_id,
        "--new_root", str(output),
        "--operation.type", "delete_episodes",
        "--operation.episode_indices", json.dumps(failed),
        "--push_to_hub", "false",
    ]

    print("\nRunning LeRobot dataset editor...\n")
    subprocess.run(command, check=True)

    # Reload and verify the newly written dataset.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cleaned = LeRobotDataset(repo_id=new_repo_id, root=str(output))
    actual_episodes = len(cleaned.meta.episodes)
    actual_frames = int(cleaned.meta.total_frames)
    remaining_original = sorted(valid_indices - set(failed))
    actual_indices = [int(row["episode_index"]) for row in cleaned.meta.episodes]

    errors = []
    if actual_episodes != kept:
        errors.append(f"episode count: expected {kept}, got {actual_episodes}")
    if actual_frames != expected_frames:
        errors.append(f"frame count: expected {expected_frames}, got {actual_frames}")
    if actual_indices != list(range(kept)):
        errors.append(f"output episode indices are not reindexed 0..{kept - 1}: {actual_indices}")

    # Ensure camera feature keys remain present.
    video_keys = set(cleaned.meta.video_keys)
    for camera in ("observation.images.front", "observation.images.wrist"):
        if camera in info.get("features", {}) and camera not in video_keys:
            errors.append(f"missing expected video feature: {camera}")

    if errors:
        print("\nOUTPUT CREATED, BUT VALIDATION FAILED:", file=sys.stderr)
        for error in errors:
            print(f" - {error}", file=sys.stderr)
        print(f"Inspect the output at: {output}", file=sys.stderr)
        return 2

    print("\nCLEANUP SUCCESSFUL")
    print(f"Output dataset: {output}")
    print(f"Episodes:       {actual_episodes}")
    print(f"Frames:         {actual_frames}")
    print(f"Video keys:     {sorted(video_keys)}")
    print("Original dataset was not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"\nLeRobot editor failed with exit code {exc.returncode}.", file=sys.stderr)
        raise SystemExit(exc.returncode or 1)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
