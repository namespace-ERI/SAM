#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

SAM_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASE_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "sft"
    / "outputs"
    / "memory_page_sft_20260403_170655"
    / "memory_page_summary_full_messages_only.jsonl"
)
DEFAULT_OPENSEEKER_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "rl"
    / "outputs"
    / "openseeker_memory_pages_run1"
    / "memory_page_summary_sft.jsonl"
)
DEFAULT_OPENRESEARCHER_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "rl"
    / "outputs"
    / "openresearcher_memory_pages_run1"
    / "memory_page_summary_sft.jsonl"
)
DEFAULT_OUTPUT_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "sft"
    / "all_data"
    / "memory_page_summary_full_messages_only_merged_rl_dedup_shuffled.jsonl"
)
DEFAULT_SUMMARY_JSON = Path(
    SAM_ROOT
    / "data_process"
    / "sft"
    / "all_data"
    / "memory_page_summary_full_messages_only_merged_rl_dedup_shuffled.summary.json"
)
DEFAULT_SEED = 42


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                raise ValueError(f"Failed to parse {path} line {line_no}: {exc}") from exc


def normalize_record(record: Dict[str, Any], source_name: str) -> Dict[str, Any]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{source_name} record missing valid `messages` field")
    return {"messages": messages}


def message_key(messages: List[Dict[str, Any]]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def collect_records(paths: Iterable[Tuple[str, Path]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: set[str] = set()
    stats: Dict[str, Any] = {"sources": {}}

    for source_name, path in paths:
        raw_count = 0
        added_count = 0
        duplicate_count = 0
        for record in iter_jsonl(path):
            raw_count += 1
            normalized = normalize_record(record, source_name)
            key = message_key(normalized["messages"])
            if key in seen:
                duplicate_count += 1
                continue
            seen.add(key)
            deduped.append(normalized)
            added_count += 1

        stats["sources"][source_name] = {
            "path": str(path),
            "raw_records": raw_count,
            "added_records": added_count,
            "duplicate_records": duplicate_count,
        }

    stats["total_unique_records"] = len(deduped)
    return deduped, stats


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-jsonl", type=Path, default=DEFAULT_BASE_JSONL)
    parser.add_argument("--openseeker-jsonl", type=Path, default=DEFAULT_OPENSEEKER_JSONL)
    parser.add_argument("--openresearcher-jsonl", type=Path, default=DEFAULT_OPENRESEARCHER_JSONL)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    inputs = [
        ("base_sft", args.base_jsonl),
        ("openseeker_rl", args.openseeker_jsonl),
        ("openresearcher_rl", args.openresearcher_jsonl),
    ]
    for _, path in inputs:
        if not path.exists():
            raise FileNotFoundError(f"Input JSONL not found: {path}")

    records, stats = collect_records(inputs)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    write_jsonl(args.output_jsonl, records)

    summary = {
        "seed": args.seed,
        "output_jsonl": str(args.output_jsonl),
        "total_unique_records": len(records),
        "sources": stats["sources"],
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
