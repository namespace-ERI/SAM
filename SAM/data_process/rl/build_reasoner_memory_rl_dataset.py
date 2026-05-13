#!/usr/bin/env python3
"""Build RL prompt data for the fixed-reasoner + memory-only environment."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from consult_rl_utils import iter_jsonl, utc_now

SAM_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "rl"
    / "outputs"
    / "openseeker_memory_pages"
    / "memory_augmented_trajectories.jsonl"
)
DEFAULT_OUTPUT_ROOT = SAM_ROOT / "data_process" / "rl" / "outputs"


def render_page_bullets(memory_pages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for page in memory_pages:
        page_num = int(page.get("page_num") or 0)
        if page_num <= 0:
            continue
        bullets = [(item or "").strip() for item in (page.get("bullets") or []) if (item or "").strip()]
        if bullets:
            rendered = "\n\n".join(item if item.lstrip().startswith("-") else f"- {item}" for item in bullets)
        else:
            rendered = "- No summary available."
        parts.append(f"Page {page_num}:\n{rendered}")
    return "\n\n".join(parts).strip()


def build_record(source: Dict[str, Any]) -> Dict[str, Any]:
    memory_pages = source.get("memory_pages") or []
    question = source.get("question") or ""
    answer = source.get("answer")
    return {
        "prompt": question,
        "label": answer,
        "metadata": {
            "trajectory_id": source.get("trajectory_id"),
            "dataset": source.get("dataset"),
            "question": question,
            "answer": answer,
            "memory_pages": memory_pages,
            "memory_page_count": int(source.get("memory_page_count") or len(memory_pages)),
            "memory_overview": render_page_bullets(memory_pages),
            "shared_memory": source.get("shared_memory", ""),
            "source_file": source.get("source_file"),
            "source_line": source.get("source_line"),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--eval-ratio", type=float, default=0.0)
    parser.add_argument("--min-memory-pages", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_jsonl.exists():
        raise FileNotFoundError(f"Input JSONL not found: {args.input_jsonl}")

    output_root = args.output_root
    if output_root is None:
        timestamp = args.input_jsonl.parent.name
        output_root = DEFAULT_OUTPUT_ROOT / f"reasoner_memory_rl_dataset_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    train_path = output_root / "reasoner_memory_rl_train.jsonl"
    eval_path = output_root / "reasoner_memory_rl_eval.jsonl"
    summary_path = output_root / "reasoner_memory_rl_summary.json"

    records: List[Dict[str, Any]] = []
    skipped_for_pages = 0

    for source in iter_jsonl(args.input_jsonl):
        memory_page_count = int(source.get("memory_page_count") or len(source.get("memory_pages") or []))
        if memory_page_count < max(1, args.min_memory_pages):
            skipped_for_pages += 1
            continue

        records.append(build_record(source))
        if args.limit > 0 and len(records) >= args.limit:
            break

    rng = random.Random(args.seed)
    rng.shuffle(records)

    eval_size = args.eval_size
    if eval_size <= 0 and args.eval_ratio > 0:
        eval_size = int(len(records) * args.eval_ratio)
    eval_size = max(0, min(eval_size, len(records)))

    eval_records = records[:eval_size]
    train_records = records[eval_size:]

    with train_path.open("w", encoding="utf-8") as f:
        for record in train_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for record in eval_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "created_at": utc_now(),
        "input_jsonl": str(args.input_jsonl),
        "output_root": str(output_root),
        "train_jsonl": str(train_path),
        "eval_jsonl": str(eval_path),
        "seed": args.seed,
        "total_records": len(records),
        "train_records": len(train_records),
        "eval_records": len(eval_records),
        "skipped_for_pages": skipped_for_pages,
        "min_memory_pages": args.min_memory_pages,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
