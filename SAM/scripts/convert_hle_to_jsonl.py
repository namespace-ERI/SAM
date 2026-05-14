#!/usr/bin/env python3
"""Convert text-only HLE questions into SAM eval JSONL format."""

import argparse
import json
import os
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc

SAM_ROOT = Path(__file__).resolve().parents[1]


def load_rows(input_path: Path) -> list[dict]:
    with pa.memory_map(str(input_path), "r") as source:
        table = ipc.open_stream(source).read_all()
    return table.to_pylist()


def is_text_only(row: dict) -> bool:
    return row.get("image", "") == ""


def to_eval_record(row: dict) -> dict:
    return {
        "id": str(row.get("id", "")),
        "question": row.get("question", ""),
        "golden_answers": row.get("answer", ""),
    }


def write_jsonl(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert text-only HLE rows into SAM eval JSONL files."
    )
    parser.add_argument(
        "--input",
        default=os.environ.get("HLE_ARROW_PATH", ""),
        help="Path to the HLE Arrow stream file. Defaults to HLE_ARROW_PATH.",
    )
    parser.add_argument(
        "--output",
        default=str(SAM_ROOT / "data" / "HLE" / "eval_full.jsonl"),
        help="Path to the full output JSONL file.",
    )
    parser.add_argument(
        "--sample-output",
        default=str(SAM_ROOT / "data" / "HLE" / "eval_500.jsonl"),
        help="Path to the sampled JSONL file.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=500,
        help="Number of rows to sample into --sample-output.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input:
        raise ValueError("--input or HLE_ARROW_PATH is required.")

    raw_rows = load_rows(Path(args.input))
    eval_rows = [to_eval_record(row) for row in raw_rows if is_text_only(row)]
    write_jsonl(eval_rows, Path(args.output))
    print(f"Wrote {len(eval_rows)} text-only records to {args.output}")

    rng = random.Random(args.seed)
    sampled = rng.sample(eval_rows, min(args.sample_size, len(eval_rows)))
    write_jsonl(sampled, Path(args.sample_output))
    print(f"Wrote {len(sampled)} sampled records to {args.sample_output}")


if __name__ == "__main__":
    main()
