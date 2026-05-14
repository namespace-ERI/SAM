#!/usr/bin/env python3
"""Export RL trajectory data from OpenSeeker and OpenResearcher.

This script builds two JSONL files under ``SAM/data_process/rl/rl_data``:

1. ``openseeker_correct_trajectories.jsonl``
   All OpenSeeker rows whose ``trajectory correctness`` is ``Correct``.

2. ``openresearcher_correct_trajectories.jsonl``
   OpenResearcher rows converted into simple ``{"role", "content"}`` messages,
   filtered to correct trajectories by matching the final answer against gold,
   deduplicated by question, then sorted by trajectory length so only the
   longest correct unique-question trajectories are kept.

The default selection policy follows the current RL data plan:
- Keep every correct OpenSeeker trajectory.
- Keep up to ``--max-openresearcher`` OpenResearcher trajectories after
  correctness filtering, deduplication, and length-based sorting.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import Dataset


DEFAULT_OPENRESEARCHER_DIR = os.environ.get("OPENRESEARCHER_DIR")
DEFAULT_OPENSEEKER_DIR = os.environ.get("OPENSEEKER_DIR")
SAM_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = SAM_ROOT / "data_process" / "rl" / "rl_data"
DEFAULT_MAX_OPENRESEARCHER = 5000


def normalize_whitespace(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def answer_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "; ".join(answer_to_text(item) for item in value)
    return str(value)


def parse_maybe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def iter_openresearcher_arrow_files(root: Path) -> List[Path]:
    return sorted(root.glob("seed_*/0.0.0/*/*.arrow"))


def iter_openseeker_arrow_files(root: Path) -> List[Path]:
    return sorted(root.glob("default/0.0.0/*/*.arrow"))


def load_arrow_dataset(path: Path) -> Dataset:
    return Dataset.from_file(str(path))


def extract_seed_name(path: Path) -> str:
    for part in path.parts:
        if part.startswith("seed_"):
            return part
    return "unknown_seed"


def normalize_question_key(question: Any, qid: Any = None) -> str:
    text = answer_to_text(question)
    text = unicodedata.normalize("NFKC", text)
    text = normalize_whitespace(text).lower()
    if text:
        return f"question::{text}"
    if qid is not None and str(qid).strip():
        return f"qid::{qid}"
    return "question::"


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
    return stripped.strip()


def unwrap_answer_text(text: str) -> str:
    cleaned = strip_code_fences(answer_to_text(text)).strip()
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = unicodedata.normalize("NFKC", cleaned)

    while True:
        updated = cleaned.strip()
        wrappers = (
            ("\\boxed{", "}"),
            ("{", "}"),
            ("[", "]"),
            ("(", ")"),
            ("<", ">"),
            ("`", "`"),
            ("$", "$"),
            ("\\(", "\\)"),
            ("\\[", "\\]"),
        )
        for prefix, suffix in wrappers:
            if updated.startswith(prefix) and updated.endswith(suffix):
                updated = updated[len(prefix) : len(updated) - len(suffix)].strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


def normalize_answer_for_match(value: Any) -> str:
    text = unwrap_answer_text(answer_to_text(value))
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = normalize_whitespace(text)
    return text.strip("\"'.,;: ")


def canonicalize_answer_for_match(value: Any) -> str:
    text = normalize_answer_for_match(value).lower()
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def clean_extracted_answer_candidate(candidate: str) -> str:
    cleaned = unwrap_answer_text(candidate)
    cleaned = re.sub(
        r"^(?:exact\s+answer|final\s+answer|answer|final)\s*[:：-]\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^(?:the\s+)?answer\s+is\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()
    return cleaned or "None"


def extract_final_answer_from_response(response: str) -> str:
    cleaned = strip_code_fences(response).replace("**", "").strip()
    if not cleaned:
        return "None"

    boxed_matches = re.findall(r"\\boxed\{([^{}]+)\}", cleaned)
    if boxed_matches:
        return clean_extracted_answer_candidate(boxed_matches[-1])

    label_patterns = (
        r"(?:exact\s+answer)\s*[:：-]\s*(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
        r"(?:final\s+answer)\s*[:：-]\s*(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
        r"(?:^|\n)\s*(?:answer)\s*[:：-]\s*(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
        r"(?:the\s+)?answer\s+is\s+(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
    )
    for pattern in label_patterns:
        matches = re.findall(pattern, cleaned, flags=re.IGNORECASE | re.DOTALL)
        for candidate in reversed(matches):
            candidate_line = candidate.splitlines()[0].strip()
            answer = clean_extracted_answer_candidate(candidate_line)
            if answer and answer.lower() != "confidence":
                return answer

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r"^(?:confidence|explanation)\b", line, flags=re.IGNORECASE):
            continue
        answer = clean_extracted_answer_candidate(line)
        if answer:
            return answer

    return "None"


def extract_choice_letter(value: Any) -> Optional[str]:
    text = normalize_answer_for_match(value)
    if not text:
        return None

    direct_match = re.fullmatch(r"\(?([A-Z])\)?", text, flags=re.IGNORECASE)
    if direct_match:
        return direct_match.group(1).upper()

    patterns = (
        r"(?:answer|option|choice)\s*(?:is|=|:)?\s*\(?([A-Z])\)?",
        r"^\(?([A-Z])\)?[.)]?$",
    )
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    return None


def try_parse_float(value: Any) -> Optional[float]:
    text = normalize_answer_for_match(value)
    if not text:
        return None
    numeric = text.replace(",", "")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", numeric):
        return None
    try:
        return float(numeric)
    except ValueError:
        return None


def answers_match(correct_answer: Any, extracted_answer: str) -> Tuple[bool, str]:
    gold_choice = extract_choice_letter(correct_answer)
    pred_choice = extract_choice_letter(extracted_answer)
    if gold_choice and pred_choice:
        return gold_choice == pred_choice, "choice_letter"

    gold_number = try_parse_float(correct_answer)
    pred_number = try_parse_float(extracted_answer)
    if gold_number is not None and pred_number is not None:
        tolerance = max(1e-6, 1e-4 * max(abs(gold_number), 1.0))
        return abs(gold_number - pred_number) <= tolerance, "numeric"

    gold_canon = canonicalize_answer_for_match(correct_answer)
    pred_canon = canonicalize_answer_for_match(extracted_answer)
    if not gold_canon or not pred_canon:
        return False, "empty"

    if gold_canon == pred_canon:
        return True, "canonical_exact"

    gold_tokens = normalize_answer_for_match(correct_answer).split()
    pred_tokens = normalize_answer_for_match(extracted_answer).split()
    if min(len(gold_tokens), len(pred_tokens)) <= 6:
        if gold_canon in pred_canon or pred_canon in gold_canon:
            return True, "short_containment"

    return False, "canonical_mismatch"


def flatten_openresearcher_text_blocks(message: Dict[str, Any]) -> str:
    blocks = message.get("content") or []
    texts: List[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        text = block.get("text")
        if text:
            texts.append(str(text))
    return "\n".join(texts).strip()


def render_openresearcher_tool_call(recipient: str, raw_text: str) -> str:
    parsed = parse_maybe_json(raw_text)
    if isinstance(parsed, dict):
        payload = {"name": recipient, "arguments": parsed}
    else:
        payload = {"name": recipient, "arguments": {"raw": raw_text.strip()}}
    rendered = json.dumps(payload, ensure_ascii=False)
    return f"<tool_call>\n{rendered}\n</tool_call>"


def render_openresearcher_tool_response(name: str, raw_text: str) -> str:
    body = raw_text.strip() or "[Empty tool response]"
    return f"<tool_response name=\"{name}\">\n{body}\n</tool_response>"


def convert_openresearcher_message(message: Dict[str, Any]) -> Optional[Dict[str, str]]:
    role = normalize_whitespace(message.get("role"))
    recipient = normalize_whitespace(message.get("recipient"))
    name = normalize_whitespace(message.get("name"))
    text = flatten_openresearcher_text_blocks(message)

    if role == "developer":
        if not text:
            return None
        return {"role": "system", "content": text}

    if role == "assistant" and recipient:
        return {"role": "assistant", "content": render_openresearcher_tool_call(recipient, text)}

    if role == "tool":
        tool_name = name or "tool"
        return {"role": "user", "content": render_openresearcher_tool_response(tool_name, text)}

    if not role or not text:
        return None

    return {"role": role, "content": text}


def convert_openresearcher_trajectory(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    trajectory: List[Dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        converted = convert_openresearcher_message(message)
        if converted is not None:
            trajectory.append(converted)
    return trajectory


def find_openresearcher_final_response(messages: Sequence[Dict[str, Any]]) -> str:
    final_responses: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if normalize_whitespace(message.get("role")) != "assistant":
            continue
        if normalize_whitespace(message.get("recipient")):
            continue
        text = flatten_openresearcher_text_blocks(message)
        if text:
            final_responses.append(text)
    return final_responses[-1] if final_responses else ""


def find_first_user_idx(trajectory: Sequence[Dict[str, str]]) -> Optional[int]:
    for idx, message in enumerate(trajectory):
        if message.get("role") == "user":
            return idx
    return None


def compute_trajectory_char_count(trajectory: Sequence[Dict[str, str]]) -> int:
    return sum(len(answer_to_text(message.get("content"))) for message in trajectory)


def trajectory_rank(
    trajectory_char_count: int,
    message_count: int,
    tool_calls: int,
    assistant_turns: int,
) -> Tuple[int, int, int, int]:
    return (
        int(trajectory_char_count),
        int(message_count),
        int(tool_calls),
        int(assistant_turns),
    )


def build_openseeker_record(row: Dict[str, Any], arrow_path: Path, row_idx: int) -> Optional[Dict[str, Any]]:
    if normalize_whitespace(row.get("trajectory correctness")).lower() != "correct":
        return None

    raw_trajectory = row.get("trajectory") or []
    trajectory: List[Dict[str, str]] = []
    for message in raw_trajectory:
        if not isinstance(message, dict):
            continue
        role = normalize_whitespace(message.get("role"))
        content = answer_to_text(message.get("content")).strip()
        if not role:
            continue
        trajectory.append({"role": role, "content": content})

    if len(trajectory) < 2 or find_first_user_idx(trajectory) is None:
        return None

    assistant_turns = sum(1 for message in trajectory if message.get("role") == "assistant")
    tool_calls = row.get("number of tool calls")
    trajectory_char_count = compute_trajectory_char_count(trajectory)
    return {
        "dataset": "OpenSeeker",
        "question": answer_to_text(row.get("question")).strip(),
        "answer": answer_to_text(row.get("answer")).strip(),
        "trajectory_correctness": "Correct",
        "number_of_tool_calls": tool_calls,
        "assistant_turns": assistant_turns,
        "message_count": len(trajectory),
        "trajectory_char_count": trajectory_char_count,
        "source_arrow_path": str(arrow_path),
        "source_row_idx": row_idx,
        "trajectory": trajectory,
    }


def build_openresearcher_common_fields(
    row: Dict[str, Any],
    arrow_path: Path,
    row_idx: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    raw_messages = row.get("messages") or []
    final_response = find_openresearcher_final_response(raw_messages)
    extracted_final_answer = extract_final_answer_from_response(final_response)
    is_match, match_method = answers_match(row.get("answer"), extracted_final_answer)
    if not is_match:
        return None, match_method

    trajectory = convert_openresearcher_trajectory(raw_messages)
    if len(trajectory) < 2:
        return None, "empty_trajectory"
    if find_first_user_idx(trajectory) is None:
        return None, "no_user"

    assistant_turns = sum(1 for message in trajectory if message.get("role") == "assistant")
    tool_calls = sum(
        1
        for message in raw_messages
        if isinstance(message, dict)
        and normalize_whitespace(message.get("role")) == "assistant"
        and normalize_whitespace(message.get("recipient"))
    )
    trajectory_char_count = compute_trajectory_char_count(trajectory)
    question = answer_to_text(row.get("question")).strip()
    answer = answer_to_text(row.get("answer")).strip()
    common = {
        "dataset": "OpenResearcher",
        "qid": row.get("qid"),
        "question": question,
        "question_key": normalize_question_key(question, row.get("qid")),
        "answer": answer,
        "trajectory_correctness": "Correct",
        "number_of_tool_calls": tool_calls,
        "assistant_turns": assistant_turns,
        "message_count": len(trajectory),
        "trajectory_char_count": trajectory_char_count,
        "status": row.get("status"),
        "attempts": row.get("attempts"),
        "chunk_idx": row.get("chunk_idx"),
        "num_chunks": row.get("num_chunks"),
        "source_seed": extract_seed_name(arrow_path),
        "source_arrow_path": str(arrow_path),
        "source_row_idx": row_idx,
        "final_response": final_response,
        "extracted_final_answer": extracted_final_answer,
        "answer_match_method": match_method,
    }
    common["trajectory"] = trajectory
    return common, "matched"


def build_openresearcher_meta(
    row: Dict[str, Any],
    arrow_path: Path,
    row_idx: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    common, reason = build_openresearcher_common_fields(row, arrow_path, row_idx)
    if common is None:
        return None, reason

    return {
        "dataset": common["dataset"],
        "qid": common["qid"],
        "question": common["question"],
        "question_key": common["question_key"],
        "answer": common["answer"],
        "trajectory_correctness": common["trajectory_correctness"],
        "number_of_tool_calls": common["number_of_tool_calls"],
        "assistant_turns": common["assistant_turns"],
        "message_count": common["message_count"],
        "trajectory_char_count": common["trajectory_char_count"],
        "status": common["status"],
        "attempts": common["attempts"],
        "chunk_idx": common["chunk_idx"],
        "num_chunks": common["num_chunks"],
        "source_seed": common["source_seed"],
        "source_arrow_path": common["source_arrow_path"],
        "source_row_idx": common["source_row_idx"],
        "extracted_final_answer": common["extracted_final_answer"],
        "answer_match_method": common["answer_match_method"],
    }, reason


def build_openresearcher_record(
    row: Dict[str, Any],
    arrow_path: Path,
    row_idx: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    common, reason = build_openresearcher_common_fields(row, arrow_path, row_idx)
    if common is None:
        return None, reason

    common.pop("question_key", None)
    return common, reason


@dataclass
class ExportStats:
    total_rows: int = 0
    kept_rows: int = 0
    skipped_empty_trajectory: int = 0
    skipped_no_user: int = 0
    skipped_answer_mismatch: int = 0


def export_openseeker(output_path: Path, dataset_root: Path) -> Dict[str, Any]:
    stats = ExportStats()
    written = 0
    with output_path.open("w", encoding="utf-8") as f:
        for arrow_path in iter_openseeker_arrow_files(dataset_root):
            dataset = load_arrow_dataset(arrow_path)
            for row_idx, row in enumerate(dataset):
                stats.total_rows += 1
                record = build_openseeker_record(row, arrow_path, row_idx)
                if record is None:
                    continue
                stats.kept_rows += 1
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    return {
        "dataset": "OpenSeeker",
        "output_path": str(output_path),
        "total_rows": stats.total_rows,
        "kept_rows": stats.kept_rows,
        "written_rows": written,
    }


def is_better_openresearcher_candidate(candidate: Dict[str, Any], existing: Dict[str, Any]) -> bool:
    candidate_rank = trajectory_rank(
        candidate["trajectory_char_count"],
        candidate["message_count"],
        candidate["number_of_tool_calls"],
        candidate["assistant_turns"],
    )
    existing_rank = trajectory_rank(
        existing["trajectory_char_count"],
        existing["message_count"],
        existing["number_of_tool_calls"],
        existing["assistant_turns"],
    )
    if candidate_rank != existing_rank:
        return candidate_rank > existing_rank

    candidate_seed = normalize_whitespace(candidate.get("source_seed"))
    existing_seed = normalize_whitespace(existing.get("source_seed"))
    if candidate_seed != existing_seed:
        return candidate_seed < existing_seed

    return int(candidate["source_row_idx"]) < int(existing["source_row_idx"])


def collect_openresearcher_candidates(dataset_root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    stats = ExportStats()
    match_reason_counts: Dict[str, int] = {}
    best_by_question: Dict[str, Dict[str, Any]] = {}
    duplicate_correct_rows = 0
    duplicate_replacements = 0

    for arrow_path in iter_openresearcher_arrow_files(dataset_root):
        dataset = load_arrow_dataset(arrow_path)
        for row_idx, row in enumerate(dataset):
            stats.total_rows += 1
            meta, reason = build_openresearcher_meta(row, arrow_path, row_idx)
            match_reason_counts[reason] = match_reason_counts.get(reason, 0) + 1
            if meta is None:
                if reason == "empty_trajectory":
                    stats.skipped_empty_trajectory += 1
                elif reason == "no_user":
                    stats.skipped_no_user += 1
                else:
                    stats.skipped_answer_mismatch += 1
                continue

            stats.kept_rows += 1
            key = meta.pop("question_key")
            existing = best_by_question.get(key)
            if existing is None:
                best_by_question[key] = meta
                continue

            duplicate_correct_rows += 1
            if is_better_openresearcher_candidate(meta, existing):
                best_by_question[key] = meta
                duplicate_replacements += 1

    candidates = list(best_by_question.values())
    candidates.sort(
        key=lambda item: trajectory_rank(
            item["trajectory_char_count"],
            item["message_count"],
            item["number_of_tool_calls"],
            item["assistant_turns"],
        ),
        reverse=True,
    )
    summary = {
        "dataset": "OpenResearcher",
        "total_rows": stats.total_rows,
        "matched_correct_rows": stats.kept_rows,
        "unique_correct_questions": len(candidates),
        "duplicate_correct_rows": duplicate_correct_rows,
        "duplicate_replacements": duplicate_replacements,
        "skipped_empty_trajectory": stats.skipped_empty_trajectory,
        "skipped_no_user": stats.skipped_no_user,
        "skipped_answer_mismatch": stats.skipped_answer_mismatch,
        "match_reason_counts": match_reason_counts,
    }
    return candidates, summary


def write_selected_openresearcher(
    output_path: Path,
    selected_meta: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    selected_lookup = {
        (item["source_arrow_path"], int(item["source_row_idx"])): index
        for index, item in enumerate(selected_meta)
    }
    selected_records: List[Optional[Dict[str, Any]]] = [None] * len(selected_meta)

    paths_to_rows: Dict[str, List[int]] = {}
    for item in selected_meta:
        paths_to_rows.setdefault(item["source_arrow_path"], []).append(int(item["source_row_idx"]))

    for source_arrow_path, row_indices in paths_to_rows.items():
        dataset = load_arrow_dataset(Path(source_arrow_path))
        for row_idx in row_indices:
            row = dataset[row_idx]
            record, reason = build_openresearcher_record(row, Path(source_arrow_path), row_idx)
            if record is None:
                raise RuntimeError(
                    f"Selected OpenResearcher row became invalid unexpectedly: "
                    f"{source_arrow_path}:{row_idx} ({reason})"
                )
            order_idx = selected_lookup[(source_arrow_path, row_idx)]
            selected_records[order_idx] = record

    written = 0
    with output_path.open("w", encoding="utf-8") as f:
        for record in selected_records:
            if record is None:
                raise RuntimeError("Missing selected OpenResearcher record during write step")
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    return {
        "dataset": "OpenResearcher",
        "output_path": str(output_path),
        "written_rows": written,
    }


def export_openresearcher_selected(
    output_path: Path,
    dataset_root: Path,
    max_rows: int,
) -> Dict[str, Any]:
    candidates, summary = collect_openresearcher_candidates(dataset_root)
    selected = candidates[: max(0, max_rows)]
    write_summary = write_selected_openresearcher(output_path, selected)
    summary.update(write_summary)
    summary["requested_rows"] = max_rows
    summary["selected_rows"] = len(selected)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openresearcher-dir", type=Path, default=DEFAULT_OPENRESEARCHER_DIR)
    parser.add_argument("--openseeker-dir", type=Path, default=DEFAULT_OPENSEEKER_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-openresearcher", type=int, default=DEFAULT_MAX_OPENRESEARCHER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.openresearcher_dir is None:
        raise ValueError("--openresearcher-dir or OPENRESEARCHER_DIR is required.")
    if args.openseeker_dir is None:
        raise ValueError("--openseeker-dir or OPENSEEKER_DIR is required.")
    ensure_dir(args.output_dir)

    openseeker_output = args.output_dir / "openseeker_correct_trajectories.jsonl"
    openresearcher_output = args.output_dir / "openresearcher_correct_trajectories.jsonl"
    summary_output = args.output_dir / "export_summary.json"

    openseeker_summary = export_openseeker(
        output_path=openseeker_output,
        dataset_root=args.openseeker_dir,
    )
    openresearcher_summary = export_openresearcher_selected(
        output_path=openresearcher_output,
        dataset_root=args.openresearcher_dir,
        max_rows=max(0, args.max_openresearcher),
    )

    summary = {
        "max_openresearcher": args.max_openresearcher,
        "combined_written_rows": (
            openseeker_summary["written_rows"] + openresearcher_summary["written_rows"]
        ),
        "openresearcher": openresearcher_summary,
        "openseeker": openseeker_summary,
    }
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
