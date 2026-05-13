#!/usr/bin/env python3
"""Select top-k OpenResearcher trajectories from a cached correct-trajectory JSONL.

Expected input records are the normalized outputs produced by
``export_correct_trajectories.py`` before deduplication / top-k selection.
This script:
1. Deduplicates by question.
2. Keeps the longest trajectory per question.
3. Sorts the unique trajectories by length and keeps the top-k rows.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

SAM_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "rl"
    / "rl_data"
    / "openresearcher_correct_trajectories_all.jsonl"
)
DEFAULT_OUTPUT_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "rl"
    / "rl_data"
    / "openresearcher_correct_trajectories.jsonl"
)
DEFAULT_SUMMARY_JSON = Path(
    SAM_ROOT
    / "data_process"
    / "rl"
    / "rl_data"
    / "openresearcher_selection_summary.json"
)
DEFAULT_TOP_K = 5000


def normalize_whitespace(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_question_key(question: Any, qid: Any = None) -> str:
    text = normalize_whitespace(question)
    text = unicodedata.normalize("NFKC", text).lower()
    if text:
        return f"question::{text}"
    if qid is not None and str(qid).strip():
        return f"qid::{qid}"
    return "question::"


def compute_trajectory_char_count(record: Dict[str, Any]) -> int:
    existing = record.get("trajectory_char_count")
    if existing is not None:
        try:
            return int(existing)
        except Exception:
            pass

    total = 0
    for message in record.get("trajectory") or []:
        if not isinstance(message, dict):
            continue
        total += len(str(message.get("content") or ""))
    return total


def compute_message_count(record: Dict[str, Any]) -> int:
    existing = record.get("message_count")
    if existing is not None:
        try:
            return int(existing)
        except Exception:
            pass
    return len(record.get("trajectory") or [])


def compute_assistant_turns(record: Dict[str, Any]) -> int:
    existing = record.get("assistant_turns")
    if existing is not None:
        try:
            return int(existing)
        except Exception:
            pass
    count = 0
    for message in record.get("trajectory") or []:
        if isinstance(message, dict) and message.get("role") == "assistant":
            count += 1
    return count


def compute_tool_calls(record: Dict[str, Any]) -> int:
    existing = record.get("number_of_tool_calls")
    if existing is not None:
        try:
            return int(existing)
        except Exception:
            pass
    return 0


def trajectory_rank(record: Dict[str, Any]) -> Tuple[int, int, int, int]:
    return (
        compute_trajectory_char_count(record),
        compute_message_count(record),
        compute_tool_calls(record),
        compute_assistant_turns(record),
    )


def is_better(candidate: Dict[str, Any], existing: Dict[str, Any]) -> bool:
    candidate_rank = trajectory_rank(candidate)
    existing_rank = trajectory_rank(existing)
    if candidate_rank != existing_rank:
        return candidate_rank > existing_rank

    candidate_seed = normalize_whitespace(candidate.get("source_seed"))
    existing_seed = normalize_whitespace(existing.get("source_seed"))
    if candidate_seed != existing_seed:
        return candidate_seed < existing_seed

    return int(candidate["_line_number"]) < int(existing["_line_number"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    best_by_question: Dict[str, Dict[str, Any]] = {}
    total_rows = 0
    duplicate_rows = 0
    replacement_rows = 0

    with args.input_jsonl.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f):
            total_rows += 1
            record = json.loads(line)
            record["_line_number"] = line_number
            key = normalize_question_key(record.get("question"), record.get("qid"))
            existing = best_by_question.get(key)
            if existing is None:
                best_by_question[key] = record
                continue

            duplicate_rows += 1
            if is_better(record, existing):
                best_by_question[key] = record
                replacement_rows += 1

    unique_records = list(best_by_question.values())
    unique_records.sort(key=trajectory_rank, reverse=True)
    selected = unique_records[: max(0, args.top_k)]

    selected_lookup = {
        int(record["_line_number"]): index
        for index, record in enumerate(selected)
    }
    selected_lines: List[str] = [""] * len(selected)

    with args.input_jsonl.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f):
            order_idx = selected_lookup.get(line_number)
            if order_idx is not None:
                selected_lines[order_idx] = line

    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for line in selected_lines:
            if not line:
                raise RuntimeError("Missing selected line during second pass")
            f.write(line)

    summary = {
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "top_k": args.top_k,
        "input_rows": total_rows,
        "unique_questions": len(unique_records),
        "duplicate_rows": duplicate_rows,
        "replacement_rows": replacement_rows,
        "selected_rows": len(selected),
    }
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
