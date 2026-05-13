#!/usr/bin/env python3
"""Convert WideSearch Arrow stream data into SAM eval JSONL format.

WideSearch exposes an `evaluation` field with scoring rules, not a plain-text
reference answer. This script can either preserve that JSON in
`golden_answers` or write an empty string for pipelines that only need inputs.
"""

import argparse
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc

SAM_ROOT = Path(__file__).resolve().parents[1]


def load_rows(input_path: Path) -> list[dict]:
    with pa.memory_map(str(input_path), "r") as source:
        table = ipc.open_stream(source).read_all()
    return table.to_pylist()


def to_eval_record(row: dict, golden_source: str) -> dict:
    if golden_source == "evaluation":
        golden_answers = row.get("evaluation", "")
    elif golden_source == "empty":
        golden_answers = ""
    else:
        raise ValueError(f"Unsupported golden source: {golden_source}")

    return {
        "id": str(row.get("instance_id", "")),
        "question": row.get("query", ""),
        "golden_answers": golden_answers,
        "language": row.get("language", ""),
    }


def write_jsonl(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert WideSearch Arrow stream data to SAM eval JSONL format."
    )
    parser.add_argument(
        "--input",
        default=str(SAM_ROOT / "data" / "WideSearch" / "wide_search-full.arrow"),
        help="Path to the WideSearch Arrow stream file.",
    )
    parser.add_argument(
        "--output",
        default=str(SAM_ROOT / "data" / "WideSearch" / "eval_full.jsonl"),
        help="Path to the full output JSONL file.",
    )
    parser.add_argument(
        "--sample-output",
        default=None,
        help="Optional path for a sampled JSONL subset.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional number of rows to sample into --sample-output.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when sampling.",
    )
    parser.add_argument(
        "--language",
        choices=["en", "zh"],
        default=None,
        help="Optionally export only one language split.",
    )
    parser.add_argument(
        "--golden-source",
        choices=["evaluation", "empty"],
        default="evaluation",
        help="What to store in golden_answers for WideSearch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_rows = load_rows(Path(args.input))
    if args.language is not None:
        raw_rows = [row for row in raw_rows if row.get("language") == args.language]

    eval_rows = [to_eval_record(row, args.golden_source) for row in raw_rows]
    write_jsonl(eval_rows, Path(args.output))
    print(f"Wrote {len(eval_rows)} records to {args.output}")

    if args.sample_size is not None:
        if not args.sample_output:
            raise ValueError("--sample-output is required when --sample-size is set.")
        rng = random.Random(args.seed)
        sampled = rng.sample(eval_rows, min(args.sample_size, len(eval_rows)))
        write_jsonl(sampled, Path(args.sample_output))
        print(f"Wrote {len(sampled)} sampled records to {args.sample_output}")


if __name__ == "__main__":
    main()
