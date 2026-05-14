#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path


ROW_PATTERN = re.compile(r"(?:^|_)row(\d+)$")
TRAIN_INDEX_PATTERN = re.compile(r"train_?(\d+)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Group JSON files under kstep by row number. "
            "Each row number becomes a folder in the output directory."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=os.environ.get("BROWSECOMP_KSTEP_DIR"),
        help="Source kstep directory. Defaults to BROWSECOMP_KSTEP_DIR.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=os.environ.get("BROWSECOMP_KSTEP_BY_ROW_DIR"),
        help=(
            "Destination directory. Defaults to BROWSECOMP_KSTEP_BY_ROW_DIR; "
            "each row number will become a child folder here."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove the output directory first if it already exists.",
    )
    return parser.parse_args()


def iter_leaf_dirs(input_dir: Path):
    for top_level_dir in sorted(input_dir.iterdir()):
        if not top_level_dir.is_dir():
            continue
        for leaf_dir in sorted(top_level_dir.iterdir()):
            if leaf_dir.is_dir():
                yield top_level_dir, leaf_dir


def extract_row_number(leaf_dir_name: str) -> str | None:
    match = ROW_PATTERN.search(leaf_dir_name)
    if not match:
        return None
    return match.group(1)


def infer_model_name(source_name: str) -> str:
    lowered = source_name.lower()
    if "qwen" in lowered:
        return "qwen"
    if "minimax" in lowered:
        return "minimax"
    if "claude" in lowered:
        return "claude"
    raise ValueError(f"Cannot infer model name from: {source_name}")


def extract_train_index(source_json: Path) -> str:
    match = TRAIN_INDEX_PATTERN.search(source_json.stem)
    if not match:
        raise ValueError(f"Cannot extract train index from filename: {source_json.name}")
    return match.group(1)


def ensure_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. "
                "Pass --overwrite to recreate it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def copy_grouped_jsons(input_dir: Path, output_dir: Path) -> tuple[int, int, int]:
    row_dir_count = 0
    copied_json_count = 0
    skipped_dir_count = 0
    created_rows: set[str] = set()

    for top_level_dir, leaf_dir in iter_leaf_dirs(input_dir):
        row_number = extract_row_number(leaf_dir.name)
        if row_number is None:
            skipped_dir_count += 1
            continue

        destination_row_dir = output_dir / row_number
        if row_number not in created_rows:
            destination_row_dir.mkdir(parents=True, exist_ok=True)
            created_rows.add(row_number)
            row_dir_count += 1

        for source_json in sorted(leaf_dir.glob("*.json")):
            model_name = infer_model_name(top_level_dir.name)
            train_index = extract_train_index(source_json)
            destination_name = f"{model_name}_{train_index}.json"
            destination_path = destination_row_dir / destination_name
            if destination_path.exists():
                raise FileExistsError(
                    f"Duplicate destination file detected for row {row_number}: {destination_path}"
                )
            shutil.copy2(source_json, destination_path)
            copied_json_count += 1

    return row_dir_count, copied_json_count, skipped_dir_count


def main() -> None:
    args = parse_args()

    if args.input_dir is None:
        raise ValueError("--input-dir or BROWSECOMP_KSTEP_DIR is required.")
    if args.output_dir is None:
        raise ValueError("--output-dir or BROWSECOMP_KSTEP_BY_ROW_DIR is required.")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist or is not a directory: {input_dir}")

    ensure_output_dir(output_dir, overwrite=args.overwrite)
    row_dir_count, copied_json_count, skipped_dir_count = copy_grouped_jsons(input_dir, output_dir)

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Created row directories: {row_dir_count}")
    print(f"Copied JSON files: {copied_json_count}")
    print(f"Skipped leaf directories without row number: {skipped_dir_count}")


if __name__ == "__main__":
    main()
