#!/usr/bin/env python3
"""Convert successful consult teacher episodes into slime RL datasets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

try:
    import tiktoken
except ImportError:
    tiktoken = None

from consult_rl_utils import DEFAULT_PREVIOUS_SUMMARY, build_consult_messages, iter_jsonl, utc_now

SAM_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_JSONL = Path(
    SAM_ROOT
    / "data_process"
    / "rl"
    / "outputs"
    / "consult_teacher"
    / "consult_teacher_episodes.jsonl"
)
DEFAULT_OUTPUT_ROOT = SAM_ROOT / "data_process" / "rl" / "outputs"


class RoughEncoder:
    def encode(self, text: str) -> List[int]:
        text = text or ""
        approx_tokens = max(1, len(text) // 4) if text else 0
        return list(range(approx_tokens))


def get_encoder():
    if tiktoken is None:
        return RoughEncoder()
    return tiktoken.get_encoding("cl100k_base")


ENCODER = get_encoder()


def stringify_messages(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for message in messages:
        parts.append(f"{message.get('role', 'unknown')}: {message.get('content', '')}")
    return "\n\n".join(parts)


def estimate_prompt_tokens(messages: List[Dict[str, Any]]) -> int:
    return len(ENCODER.encode(stringify_messages(messages)))


def build_rl_record(
    episode: Dict[str, Any],
    step: Dict[str, Any],
    *,
    sample_mode: str,
) -> Dict[str, Any]:
    goal = (episode.get("planner") or {}).get("goal") or ""
    previous_summary = step.get("previous_summary") or DEFAULT_PREVIOUS_SUMMARY
    page_content = step.get("page_raw_content") or "[Empty page]"
    prompt_messages = build_consult_messages(
        goal=goal,
        previous_summary=previous_summary,
        page_content=page_content,
    )
    prompt_token_estimate = estimate_prompt_tokens(prompt_messages)

    metadata = {
        "rl_task": "memory_consult_final_step",
        "sample_mode": sample_mode,
        "question": episode.get("question"),
        "gold_answer": episode.get("gold_answer"),
        "trajectory_id": episode.get("trajectory_id"),
        "goal": goal,
        "selected_pages": (episode.get("planner") or {}).get("selected_pages") or [],
        "selected_page_count": len((episode.get("planner") or {}).get("selected_pages") or []),
        "consult_step_index": step.get("step_index"),
        "consult_step_count": len(episode.get("consult_trace") or []),
        "page_num": step.get("page_num"),
        "previous_summary": previous_summary,
        "teacher_step_summary": step.get("summary_after_step"),
        "teacher_final_summary": episode.get("final_consult_summary"),
        "planner_strategy": (episode.get("planner") or {}).get("strategy"),
        "planner_used_fallback": bool((episode.get("planner") or {}).get("used_fallback")),
        "prompt_token_estimate": prompt_token_estimate,
        "episode_correct": bool(episode.get("episode_correct")),
        "reward_mode": "verifier_qa",
    }

    return {
        "prompt": prompt_messages,
        "label": episode.get("gold_answer"),
        "metadata": metadata,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-episodes", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--eval-ratio", type=float, default=0.0)
    parser.add_argument("--sample-mode", choices=("final_step",), default="final_step")
    parser.add_argument("--min-selected-pages", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.teacher_episodes.exists():
        raise FileNotFoundError(f"Teacher episode file not found: {args.teacher_episodes}")

    output_root = args.output_root
    if output_root is None:
        timestamp = args.teacher_episodes.parent.name
        output_root = DEFAULT_OUTPUT_ROOT / f"consult_rl_dataset_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    train_path = output_root / "consult_rl_train.jsonl"
    eval_path = output_root / "consult_rl_eval.jsonl"
    summary_path = output_root / "consult_rl_dataset_summary.json"

    records: List[Dict[str, Any]] = []
    skipped_incorrect = 0
    skipped_missing_trace = 0
    skipped_min_pages = 0

    for episode in iter_jsonl(args.teacher_episodes):
        if not episode.get("episode_correct"):
            skipped_incorrect += 1
            continue
        consult_trace = episode.get("consult_trace") or []
        if not consult_trace:
            skipped_missing_trace += 1
            continue
        selected_pages = (episode.get("planner") or {}).get("selected_pages") or []
        if len(selected_pages) < max(1, args.min_selected_pages):
            skipped_min_pages += 1
            continue

        if args.sample_mode == "final_step":
            candidate_steps = [consult_trace[-1]]
        else:
            candidate_steps = []

        for step in candidate_steps:
            records.append(build_rl_record(episode, step, sample_mode=args.sample_mode))
            if args.limit > 0 and len(records) >= args.limit:
                break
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

    with train_path.open("w", encoding="utf-8") as train_file:
        for record in train_records:
            train_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as eval_file:
        for record in eval_records:
            eval_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    prompt_lengths = [int((record.get("metadata") or {}).get("prompt_token_estimate") or 0) for record in records]
    summary = {
        "created_at": utc_now(),
        "teacher_episodes": str(args.teacher_episodes),
        "output_root": str(output_root),
        "train_jsonl": str(train_path),
        "eval_jsonl": str(eval_path),
        "sample_mode": args.sample_mode,
        "seed": args.seed,
        "eval_size": eval_size,
        "total_records": len(records),
        "train_records": len(train_records),
        "eval_records": len(eval_records),
        "skipped_incorrect": skipped_incorrect,
        "skipped_missing_trace": skipped_missing_trace,
        "skipped_min_pages": skipped_min_pages,
        "prompt_token_estimate_min": min(prompt_lengths) if prompt_lengths else 0,
        "prompt_token_estimate_avg": mean(prompt_lengths) if prompt_lengths else 0,
        "prompt_token_estimate_max": max(prompt_lengths) if prompt_lengths else 0,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
