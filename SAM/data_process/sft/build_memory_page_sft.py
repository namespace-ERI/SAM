#!/usr/bin/env python3
"""
Build SFT data for the page-summary ability of SAM's memory agent.

This script is intentionally standalone and does not depend on gizmo_runtime.

Pipeline
--------
1. `preprocess`
   Normalize OpenSeeker trajectories into a clean JSONL file.

2. `generate`
   Replay each normalized trajectory with the exact context-management behavior
   from `SAM/inference/single_agent_react_with_memory.py`. Whenever the context
   budget is exceeded before an assistant turn, serialize the whole live window,
   call a strong model with the same memory-agent prompt used by
   `SAM/inference/memory_agent.py`, parse the response with the same rules, and
   save one SFT sample.

Why normalization and generation are separate
---------------------------------------------
The exact future flush points depend on previously generated page summaries,
because those summaries are injected back into the first user message and affect
token counts. Therefore, preprocessing only normalizes the raw trajectories;
exact window extraction is done during the generation replay stage.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import copy
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

try:
    import tiktoken
except ImportError:
    tiktoken = None


# Copied verbatim from SAM/inference/single_agent_react_with_memory.py
MEMORY_SECTION_MARKER = (
    "\n\n"
    "## Exploration Memory\n"
    "Below is a concise summary of your earlier exploration windows, organized by pages. "
    "Each page corresponds to one previously flushed context window. "
    "Earlier live context may have been removed to fit the context window, "
    "but these page summaries tell you what was explored before.\n"
    "- To retrieve the full raw content, use the `memory` tool. "
    "Read the page summaries below, then pick ONLY the pages relevant to your current goal "
    ". Do NOT select all pages.\n"
)

TRUNCATION_NOTICE_TAG = "[Context Window Notice]"
MAX_CONTEXT_WINDOW_TOKENS = 64 * 1024

# Copied verbatim from SAM/inference/memory_agent.py
_BULLET_SYSTEM = (
    "You are a memory manager for a research agent. Your job is to compress the prior "
    "conversation and tool-use history into a concise working memory that helps the next agent "
    "continue the task without rereading the full transcript.\n\n"

    "Write a factual summary of what has already been explored, tried, confirmed, and left unresolved. "
    "Preserve only information that is useful for continuing the work. Omit chit-chat, stylistic details, "
    "and repeated content unless it affects the task.\n\n"

    "Your summary should prioritize:\n"
    "1. The user's goal, constraints, and preferences.\n"
    "2. Key facts established during the conversation.\n"
    "3. Tools used and the most important results from them.\n"
    "4. Partial conclusions, promising leads, and failed approaches.\n"
    "5. Open questions, uncertainties, and what still needs to be done next.\n\n"

    "When relevant, include:\n"
    "- filenames, URLs, document names, entities, dates, and parameters already examined;\n"
    "- specific findings from tool outputs;\n"
    "- decisions already made and why;\n"
    "- unresolved blockers or ambiguities.\n\n"

    "Requirements:\n"
    "- Be concise but information-dense.\n"
    "- Be factual and do not invent details.\n"
    "- Distinguish clearly between confirmed findings and tentative inferences.\n"
    "- Focus on continuation value: include what the next agent needs in order to pick up the work immediately.\n"
    "- Avoid full sentences when bullets are more efficient.\n"
    "- Do not address the user. Do not add preamble or commentary.\n"
    "- Output only the summary."
)

_WINDOW_SUMMARY_USER_TEMPLATE = (
    "Previous conversation and tool-use history:\n"
    "{window_content}\n\n"
    "Summarize it for continuation. Output only the summary."
)


class RoughEncoder:
    """Fallback used only when tiktoken is unavailable."""

    def encode(self, text: str) -> List[int]:
        text = text or ""
        approx_tokens = max(1, len(text) // 4) if text else 0
        return list(range(approx_tokens))


def get_encoder():
    if tiktoken is None:
        print(
            "[Warning] `tiktoken` is not installed. Falling back to a rough token estimator. "
            "Install `tiktoken` for exact alignment with single_agent_react_with_memory.py."
        )
        return RoughEncoder()
    return tiktoken.get_encoding("cl100k_base")


ENCODER = get_encoder()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_jsonl_line(path: Path, record: Dict[str, Any], mode: str = "a") -> None:
    ensure_parent(path)
    with path.open(mode, encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                raise ValueError(f"Failed to parse JSONL {path} line {line_no}: {exc}") from exc


def iter_arrow(path: Path) -> Iterator[Dict[str, Any]]:
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except ImportError as exc:
        raise ImportError(
            "Reading .arrow shards requires `pyarrow`. "
            "Please install it in your current environment."
        ) from exc

    source = pa.memory_map(str(path), "r")
    reader = None
    try:
        try:
            reader = ipc.open_file(source)
            for batch_idx in range(reader.num_record_batches):
                batch = reader.get_batch(batch_idx)
                for row in batch.to_pylist():
                    yield row
        except Exception:
            reader = ipc.open_stream(source)
            for batch in reader:
                for row in batch.to_pylist():
                    yield row
    finally:
        try:
            source.close()
        except Exception:
            pass


def stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
            else:
                text = str(item)
            if text:
                parts.append(str(text))
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def count_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += len(ENCODER.encode(stringify_content(msg.get("content"))))
    return total


def build_truncation_notice(state: Dict[str, Any]) -> str:
    dropped_windows = int(state.get("dropped_windows", 0))
    if dropped_windows <= 0:
        return ""
    return (
        "To fit the context window, earlier exploration windows were truncated and saved "
        "into Exploration Memory pages. Use the `memory` tool to retrieve them when needed."
    )


def serialize_window_messages(messages: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for idx, msg in enumerate(messages, start=1):
        content = stringify_content(msg.get("content")).strip()
        if not content:
            continue

        role = msg.get("role", "unknown")
        if role == "user" and content.startswith("<tool_response>"):
            label = "Tool Response"
        else:
            label = str(role).title()

        parts.append(f"### {label} {idx}\n{content}")
    return "\n\n".join(parts).strip()


def render_page_summary(summary: str) -> str:
    text = (summary or "").strip()
    if not text:
        return "- Explored a new direction"
    if "\n" not in text:
        return f"- {text}"
    return text


def build_shared_memory_for_window_pages(memory_pages: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for page in memory_pages:
        bullets = [(item or "").strip() for item in page.get("bullets", []) if (item or "").strip()]
        if not bullets:
            continue
        rendered = "\n\n".join(render_page_summary(item) for item in bullets)
        parts.append(f"Page {page['page_num']}:\n{rendered}")
    return "\n\n".join(parts)


def append_window_page(state: Dict[str, Any], raw_window: str, summary: str) -> int:
    raw_content = raw_window.strip() or "[Empty window]"
    wrapped_raw = f"### Window {state.get('round', 0)}\n{raw_content}"

    pages = state["memory_pages"]
    page_num = len(pages) + 1
    pages.append(
        {
            "page_num": page_num,
            "bullets": [(summary or "").strip() or "Explored a new direction"],
            "raw_content": wrapped_raw,
            "token_count": len(ENCODER.encode(wrapped_raw)),
            "entry_count": 1,
        }
    )
    return page_num


def find_first_user_idx(messages: Sequence[Dict[str, Any]]) -> Optional[int]:
    for i, msg in enumerate(messages):
        if msg.get("role") == "user":
            return i
    return None


def keep_only_system_and_first_user(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    user_idx = find_first_user_idx(messages)
    if user_idx is None:
        return [copy.deepcopy(msg) for msg in messages]
    return [copy.deepcopy(msg) for msg in messages[: user_idx + 1]]


def extract_live_window_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    user_idx = find_first_user_idx(messages)
    if user_idx is None:
        return []
    return [copy.deepcopy(msg) for msg in messages[user_idx + 1 :]]


def sync_first_user_message(
    messages: List[Dict[str, Any]],
    state: Dict[str, Any],
    original_user_content: Optional[str],
) -> Optional[str]:
    user_idx = find_first_user_idx(messages)
    if user_idx is None:
        return original_user_content

    if original_user_content is None:
        original_user_content = stringify_content(messages[user_idx].get("content"))

    if state.get("dropped_windows", 0) > 0:
        state["truncation_notice"] = build_truncation_notice(state)
    else:
        state["truncation_notice"] = ""

    content = original_user_content or ""
    notice = state.get("truncation_notice", "")
    if notice:
        content += f"\n\n{TRUNCATION_NOTICE_TAG}\n{notice}"

    shared_memory = state.get("shared_memory", "")
    if shared_memory:
        content += MEMORY_SECTION_MARKER + shared_memory

    messages[user_idx]["content"] = content
    return original_user_content


def strip_thinking(raw: str) -> str:
    text = (raw or "").strip()
    lower = text.lower()
    end_tag = "</think>"

    if end_tag in lower:
        idx = lower.rfind(end_tag)
        after = text[idx + len(end_tag) :].strip()
        if after:
            return after
        import re

        return re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()

    if "<think>" in lower:
        return text[: lower.find("<think>")].strip()

    return text


def parse_summary(raw: str) -> str:
    cleaned = strip_thinking(raw).strip()
    if not cleaned:
        return "Explored a new direction"

    lines = cleaned.splitlines()
    if lines and lines[0].strip().upper().startswith("BULLET:"):
        lines[0] = lines[0].split(":", 1)[1].strip()
        cleaned = "\n".join(lines).strip()

    return cleaned or "Explored a new direction"


def sanitize_filename(name: str) -> str:
    safe = []
    for ch in name:
        if ch.isalnum() or ch in {"-", "_", "."}:
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe)


def resolve_input_files(input_path: str) -> List[Path]:
    raw = str(input_path)
    if any(token in raw for token in ["*", "?", "["]):
        files = sorted(Path().glob(raw))
    else:
        path = Path(raw)
        if path.is_file():
            files = [path]
        elif path.is_dir():
            arrow_files = sorted(p for p in path.rglob("*.arrow") if p.is_file())
            if arrow_files:
                files = arrow_files
            else:
                files = sorted(
                    p
                    for p in path.rglob("*.jsonl")
                    if p.is_file() and not p.name.endswith(".pretty.jsonl")
                )
        else:
            raise FileNotFoundError(f"Input path not found: {input_path}")

    files = [p.resolve() for p in files if p.suffix in {".jsonl", ".arrow"}]
    if not files:
        raise FileNotFoundError(f"No supported input files (.jsonl or .arrow) found under: {input_path}")
    return files


def iter_records_from_file(path: Path) -> Iterator[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        yield from iter_jsonl(path)
        return
    if path.suffix == ".arrow":
        yield from iter_arrow(path)
        return
    raise ValueError(f"Unsupported input file type: {path}")


@dataclass
class PreprocessStats:
    total_read: int = 0
    total_written: int = 0
    total_skipped: int = 0
    total_eligible: int = 0
    total_ineligible: int = 0


class MemorySummaryCaller:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        max_response_tokens: int,
        temperature: float,
        request_timeout_s: Optional[float],
        max_retries: int,
        retry_sleep_s: float,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "`openai` is required for generate/all stages. "
                "Install it before calling the summary model."
            ) from exc

        self.model = model
        self.max_response_tokens = max_response_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_sleep_s = retry_sleep_s

        client_kwargs: Dict[str, Any] = {"api_key": api_key, "base_url": base_url}
        if request_timeout_s is not None:
            client_kwargs["timeout"] = request_timeout_s
        self.client = OpenAI(**client_kwargs)

    def summarize_window(self, raw_window: str) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": _BULLET_SYSTEM},
            {
                "role": "user",
                "content": _WINDOW_SUMMARY_USER_TEMPLATE.format(
                    window_content=raw_window or "[Empty window]",
                ),
            },
        ]

        raw_response = ""
        errors: List[str] = []
        attempts = 0
        for attempt in range(self.max_retries):
            attempts = attempt + 1
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_response_tokens,
                    temperature=self.temperature,
                )
                content = response.choices[0].message.content
                if content and content.strip():
                    raw_response = content.strip()
                    break
                errors.append("Empty response")
            except Exception as exc:
                errors.append(str(exc))

            if attempt < self.max_retries - 1:
                time.sleep(self.retry_sleep_s)

        summary = parse_summary(raw_response)
        return {
            "messages": messages,
            "raw_response": raw_response,
            "summary": summary,
            "attempts": attempts,
            "errors": errors,
        }


class MockMemorySummaryCaller:
    """Lightweight fallback for pipeline validation without an API dependency."""

    def summarize_window(self, raw_window: str) -> Dict[str, Any]:
        compact = " ".join((raw_window or "").split())
        if len(compact) > 220:
            compact = compact[:217].rstrip() + "..."
        raw_response = compact or "Explored a new direction"
        return {
            "messages": [
                {"role": "system", "content": _BULLET_SYSTEM},
                {
                    "role": "user",
                    "content": _WINDOW_SUMMARY_USER_TEMPLATE.format(
                        window_content=raw_window or "[Empty window]",
                    ),
                },
            ],
            "raw_response": raw_response,
            "summary": parse_summary(raw_response),
            "attempts": 1,
            "errors": [],
        }


SummaryCaller = MemorySummaryCaller | MockMemorySummaryCaller
_CALLER_LOCAL = threading.local()


def build_summary_caller(args: argparse.Namespace) -> SummaryCaller:
    if args.mock_summary:
        return MockMemorySummaryCaller()
    return MemorySummaryCaller(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_response_tokens=args.max_response_tokens,
        temperature=args.temperature,
        request_timeout_s=args.request_timeout_s,
        max_retries=args.max_retries,
        retry_sleep_s=args.retry_sleep_s,
    )


def get_thread_summary_caller(args: argparse.Namespace) -> SummaryCaller:
    caller = getattr(_CALLER_LOCAL, "summary_caller", None)
    if caller is None:
        caller = build_summary_caller(args)
        _CALLER_LOCAL.summary_caller = caller
    return caller


def normalize_trajectory_record(
    raw_record: Dict[str, Any],
    source_file: Path,
    source_line: int,
) -> Optional[Dict[str, Any]]:
    question = stringify_content(raw_record.get("question")).strip()
    answer = stringify_content(raw_record.get("answer")).strip()
    raw_trajectory = raw_record.get("trajectory")
    if not isinstance(raw_trajectory, list) or not raw_trajectory:
        return None

    trajectory: List[Dict[str, str]] = []
    for msg in raw_trajectory:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip()
        if not role:
            continue
        content = stringify_content(msg.get("content"))
        trajectory.append({"role": role, "content": content})

    if len(trajectory) < 2:
        return None

    first_user_idx = find_first_user_idx(trajectory)
    if first_user_idx is None:
        return None

    trajectory_id = f"{source_file.stem}__line_{source_line:06d}"
    assistant_turns = sum(1 for msg in trajectory if msg.get("role") == "assistant")

    return {
        "trajectory_id": trajectory_id,
        "source_file": str(source_file),
        "source_line": source_line,
        "question": question,
        "answer": answer,
        "number_of_tool_calls": raw_record.get("number of tool calls"),
        "trajectory_correctness": raw_record.get("trajectory correctness"),
        "assistant_turns": assistant_turns,
        "message_count": len(trajectory),
        "trajectory": trajectory,
    }


def trajectory_can_generate_sample(
    trajectory: Sequence[Dict[str, Any]],
    context_window: int,
) -> bool:
    """Return True if replay under the given context window would flush at least once."""
    if context_window <= 0:
        return False

    state: Dict[str, Any] = {
        "round": 0,
        "shared_memory": "",
        "memory_pages": [],
        "dropped_windows": 0,
        "truncation_notice": "",
    }
    current_messages: List[Dict[str, str]] = []
    original_user_content: Optional[str] = None

    for msg in trajectory:
        msg_copy = {"role": msg["role"], "content": msg["content"]}
        if msg_copy["role"] == "assistant":
            working_messages = copy.deepcopy(current_messages)
            original_user_content = sync_first_user_message(
                working_messages,
                state,
                original_user_content,
            )
            if count_tokens(working_messages) > context_window:
                return bool(extract_live_window_messages(working_messages))
        current_messages.append(msg_copy)

    return False


def preprocess_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    input_files = resolve_input_files(args.input)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = Path(args.preprocessed_path).resolve()
    stats = PreprocessStats()
    effective_context_window = min(args.context_window, MAX_CONTEXT_WINDOW_TOKENS)

    if args.max_trajectories is not None and args.max_trajectories < 0:
        raise ValueError("--max-trajectories must be >= 0")
    if args.start_index < 0:
        raise ValueError("--start-index must be >= 0")

    eligible_written = 0
    global_index = -1
    with normalized_path.open("w", encoding="utf-8") as out_f:
        for file_path in input_files:
            for source_line, raw_record in enumerate(iter_records_from_file(file_path), start=1):
                if args.max_trajectories is not None and eligible_written >= args.max_trajectories:
                    break

                stats.total_read += 1
                global_index += 1

                if global_index < args.start_index:
                    continue

                normalized = normalize_trajectory_record(raw_record, file_path, source_line)
                if normalized is None:
                    stats.total_skipped += 1
                    continue

                can_generate_sample = trajectory_can_generate_sample(
                    normalized["trajectory"],
                    effective_context_window,
                )
                normalized["can_generate_sample"] = can_generate_sample
                normalized["eligibility_context_window"] = effective_context_window

                if can_generate_sample:
                    stats.total_eligible += 1
                else:
                    stats.total_ineligible += 1

                if args.max_trajectories is not None and not can_generate_sample:
                    continue

                out_f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                stats.total_written += 1
                if can_generate_sample:
                    eligible_written += 1

            if args.max_trajectories is not None and eligible_written >= args.max_trajectories:
                break

    metadata = {
        "stage": "preprocess",
        "created_at": utc_now(),
        "input": str(args.input),
        "input_files": [str(p) for p in input_files],
        "output_dir": str(output_dir),
        "preprocessed_path": str(normalized_path),
        "start_index": args.start_index,
        "max_trajectories": args.max_trajectories,
        "context_window_effective": effective_context_window,
        "stats": {
            "total_read": stats.total_read,
            "total_written": stats.total_written,
            "total_skipped": stats.total_skipped,
            "total_eligible": stats.total_eligible,
            "total_ineligible": stats.total_ineligible,
        },
    }
    save_json(output_dir / "preprocess_meta.json", metadata)
    return metadata


def replay_trajectory_and_generate(
    record: Dict[str, Any],
    caller: SummaryCaller,
    context_window: int,
) -> Dict[str, Any]:
    trajectory = record["trajectory"]
    state: Dict[str, Any] = {
        "round": 0,
        "shared_memory": "",
        "memory_pages": [],
        "dropped_windows": 0,
        "truncation_notice": "",
    }

    current_messages: List[Dict[str, str]] = []
    original_user_content: Optional[str] = None
    samples: List[Dict[str, Any]] = []
    assistant_turn = 0

    for message_index, msg in enumerate(trajectory):
        msg_copy = {"role": msg["role"], "content": msg["content"]}

        if msg_copy["role"] == "assistant":
            assistant_turn += 1
            working_messages = copy.deepcopy(current_messages)
            original_user_content = sync_first_user_message(
                working_messages,
                state,
                original_user_content,
            )
            input_token_count_before = count_tokens(working_messages)

            if context_window > 0 and input_token_count_before > context_window:
                protected = keep_only_system_and_first_user(working_messages)
                window_messages = extract_live_window_messages(working_messages)

                if window_messages:
                    raw_window = serialize_window_messages(window_messages)
                    summary_result = caller.summarize_window(raw_window=raw_window)

                    state["round"] = int(state.get("round", 0)) + 1
                    page_num = append_window_page(
                        state=state,
                        raw_window=raw_window,
                        summary=summary_result["summary"],
                    )
                    state["dropped_windows"] = int(state.get("dropped_windows", 0)) + 1
                    state["shared_memory"] = build_shared_memory_for_window_pages(state["memory_pages"])

                    working_messages = copy.deepcopy(protected)
                    original_user_content = sync_first_user_message(
                        working_messages,
                        state,
                        original_user_content,
                    )
                    input_token_count_after = count_tokens(working_messages)

                    prompt_user = _WINDOW_SUMMARY_USER_TEMPLATE.format(
                        window_content=raw_window or "[Empty window]",
                    )

                    sample = {
                        "window_id": f"{record['trajectory_id']}__page_{page_num:03d}",
                        "trajectory_id": record["trajectory_id"],
                        "source_file": record["source_file"],
                        "source_line": record["source_line"],
                        "window_index": page_num,
                        "trigger_assistant_turn": assistant_turn,
                        "trigger_message_index": message_index,
                        "context_window": context_window,
                        "question": record.get("question", ""),
                        "answer": record.get("answer", ""),
                        "trajectory_correctness": record.get("trajectory_correctness"),
                        "number_of_tool_calls": record.get("number_of_tool_calls"),
                        "window_message_count": len(window_messages),
                        "window_char_count": len(raw_window),
                        "window_token_count": len(ENCODER.encode(raw_window)),
                        "input_token_count_before_flush": input_token_count_before,
                        "input_token_count_after_flush": input_token_count_after,
                        "still_over_budget_after_flush": input_token_count_after > context_window,
                        "raw_window": raw_window,
                        "summary": summary_result["summary"],
                        "raw_response": summary_result["raw_response"],
                        "llm_attempts": summary_result["attempts"],
                        "llm_errors": summary_result["errors"],
                        "prompt_system": _BULLET_SYSTEM,
                        "prompt_user": prompt_user,
                        "shared_memory_after": state["shared_memory"],
                        "messages": [
                            {"role": "system", "content": _BULLET_SYSTEM},
                            {"role": "user", "content": prompt_user},
                            {"role": "assistant", "content": summary_result["summary"]},
                        ],
                    }
                    samples.append(sample)
                else:
                    working_messages = copy.deepcopy(protected)
                    original_user_content = sync_first_user_message(
                        working_messages,
                        state,
                        original_user_content,
                    )

            current_messages = working_messages

        current_messages.append(msg_copy)

    return {
        "trajectory_id": record["trajectory_id"],
        "source_file": record["source_file"],
        "source_line": record["source_line"],
        "question": record.get("question", ""),
        "answer": record.get("answer", ""),
        "trajectory_correctness": record.get("trajectory_correctness"),
        "window_count": len(samples),
        "samples": samples,
        "created_at": utc_now(),
    }


def flush_and_fsync(file_obj: Any) -> None:
    file_obj.flush()
    os.fsync(file_obj.fileno())


def sample_to_sft_record(sample: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": sample["window_id"],
        "messages": sample["messages"],
        "metadata": {
            "trajectory_id": sample["trajectory_id"],
            "window_index": sample["window_index"],
            "source_file": sample["source_file"],
            "source_line": sample["source_line"],
            "context_window": sample["context_window"],
            "trajectory_correctness": sample.get("trajectory_correctness"),
            "trigger_assistant_turn": sample["trigger_assistant_turn"],
        },
    }


class IncrementalMergedWriter:
    def __init__(
        self,
        output_dir: Path,
        full_output_path: Path,
        sft_output_path: Path,
        resume: bool,
    ) -> None:
        self.output_dir = output_dir
        self.full_output_path = full_output_path
        self.sft_output_path = sft_output_path
        self.progress_path = output_dir / "merged_trajectory_ids.txt"

        ensure_parent(self.full_output_path)
        ensure_parent(self.sft_output_path)
        ensure_parent(self.progress_path)

        if not resume:
            for path in [self.full_output_path, self.sft_output_path, self.progress_path]:
                if path.exists():
                    path.unlink()

        self.merged_trajectory_ids = self._load_merged_trajectory_ids()
        self.full_f = self.full_output_path.open("a", encoding="utf-8")
        self.sft_f = self.sft_output_path.open("a", encoding="utf-8")
        self.progress_f = self.progress_path.open("a", encoding="utf-8")

    def _load_merged_trajectory_ids(self) -> set[str]:
        ids: set[str] = set()
        if self.progress_path.exists():
            with self.progress_path.open("r", encoding="utf-8") as f:
                for line in f:
                    trajectory_id = line.strip()
                    if trajectory_id:
                        ids.add(trajectory_id)
            return ids

        if self.full_output_path.exists():
            for record in iter_jsonl(self.full_output_path):
                trajectory_id = str(record.get("trajectory_id", "")).strip()
                if trajectory_id:
                    ids.add(trajectory_id)
        return ids

    def has_trajectory(self, trajectory_id: str) -> bool:
        return trajectory_id in self.merged_trajectory_ids

    def append_payload(self, payload: Dict[str, Any]) -> bool:
        trajectory_id = payload["trajectory_id"]
        if self.has_trajectory(trajectory_id):
            return False

        samples = payload.get("samples", [])
        if samples:
            full_block = "".join(
                json.dumps(sample, ensure_ascii=False) + "\n"
                for sample in samples
            )
            sft_block = "".join(
                json.dumps(sample_to_sft_record(sample), ensure_ascii=False) + "\n"
                for sample in samples
            )
            self.full_f.write(full_block)
            self.sft_f.write(sft_block)
            flush_and_fsync(self.full_f)
            flush_and_fsync(self.sft_f)

        self.progress_f.write(f"{trajectory_id}\n")
        flush_and_fsync(self.progress_f)
        self.merged_trajectory_ids.add(trajectory_id)
        return True

    def close(self) -> None:
        for file_obj in [self.full_f, self.sft_f, self.progress_f]:
            file_obj.close()

    def __enter__(self) -> "IncrementalMergedWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def resolve_record_eligibility(
    record: Dict[str, Any],
    effective_context_window: int,
) -> bool:
    can_generate_sample = record.get("can_generate_sample")
    eligibility_context_window = record.get("eligibility_context_window")
    if (
        can_generate_sample is None
        or eligibility_context_window != effective_context_window
    ):
        return trajectory_can_generate_sample(
            record["trajectory"],
            effective_context_window,
        )
    return bool(can_generate_sample)


def print_generate_progress(
    *,
    scanned: int,
    eligible: int,
    productive: int,
    windows: int,
    skipped_ineligible: int,
    started_at: float,
    in_flight: int = 0,
) -> None:
    elapsed = time.time() - started_at
    suffix = f" in_flight={in_flight}" if in_flight > 0 else ""
    print(
        f"[Generate] scanned={scanned} eligible={eligible} "
        f"productive={productive} windows={windows} "
        f"skipped_ineligible={skipped_ineligible}{suffix} elapsed={elapsed:.1f}s"
    )


def generate_single_trajectory(
    record: Dict[str, Any],
    args: argparse.Namespace,
    context_window: int,
) -> Dict[str, Any]:
    caller = get_thread_summary_caller(args)
    try:
        return replay_trajectory_and_generate(
            record=record,
            caller=caller,
            context_window=context_window,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed while generating trajectory {record['trajectory_id']}"
        ) from exc


def merge_trajectory_outputs(
    normalized_path: Path,
    per_trajectory_dir: Path,
    full_output_path: Path,
    sft_output_path: Path,
    allowed_trajectory_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    total_trajectories = 0
    trajectories_with_windows = 0
    total_windows = 0

    ensure_parent(full_output_path)
    ensure_parent(sft_output_path)
    with full_output_path.open("w", encoding="utf-8") as full_f, sft_output_path.open(
        "w", encoding="utf-8"
    ) as sft_f:
        for record in iter_jsonl(normalized_path):
            if (
                allowed_trajectory_ids is not None
                and record["trajectory_id"] not in allowed_trajectory_ids
            ):
                continue

            total_trajectories += 1
            trajectory_path = per_trajectory_dir / f"{sanitize_filename(record['trajectory_id'])}.json"
            if not trajectory_path.exists():
                continue

            payload = load_json(trajectory_path)
            samples = payload.get("samples", [])
            if samples:
                trajectories_with_windows += 1

            for sample in samples:
                full_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                sft_record = sample_to_sft_record(sample)
                sft_f.write(json.dumps(sft_record, ensure_ascii=False) + "\n")
                total_windows += 1

    return {
        "total_trajectories": total_trajectories,
        "trajectories_with_windows": trajectories_with_windows,
        "total_windows": total_windows,
    }


def generate_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    normalized_path = Path(args.preprocessed_path).resolve()
    if not normalized_path.exists():
        raise FileNotFoundError(
            f"Preprocessed trajectories not found: {normalized_path}. "
            "Run --stage preprocess or --stage all first."
        )

    if not args.mock_summary and (not args.model or not args.base_url):
        raise ValueError("--model and --base-url are required for generate/all stages")
    if args.num_workers <= 0:
        raise ValueError("--num-workers must be >= 1")
    if args.log_every <= 0:
        raise ValueError("--log-every must be >= 1")

    effective_context_window = min(args.context_window, MAX_CONTEXT_WINDOW_TOKENS)
    if args.context_window != effective_context_window:
        print(
            "[Info] Requested context window "
            f"{args.context_window} exceeds page-memory hard cap; using {effective_context_window}."
        )

    per_trajectory_dir = output_dir / "per_trajectory"
    per_trajectory_dir.mkdir(parents=True, exist_ok=True)

    processed_trajectories = 0
    productive_trajectories = 0
    skipped_ineligible_trajectories = 0
    generated_windows = 0
    started_at = time.time()
    scanned_trajectories = 0
    full_output_path = Path(args.full_output_path).resolve()
    sft_output_path = Path(args.sft_output_path).resolve()

    with IncrementalMergedWriter(
        output_dir=output_dir,
        full_output_path=full_output_path,
        sft_output_path=sft_output_path,
        resume=args.resume,
    ) as merged_writer:
        if args.num_workers == 1:
            for idx, record in enumerate(iter_jsonl(normalized_path), start=1):
                scanned_trajectories = idx
                if (
                    args.max_trajectories is not None
                    and processed_trajectories >= args.max_trajectories
                ):
                    break

                if not resolve_record_eligibility(record, effective_context_window):
                    skipped_ineligible_trajectories += 1
                    if idx % args.log_every == 0:
                        print_generate_progress(
                            scanned=idx,
                            eligible=processed_trajectories,
                            productive=productive_trajectories,
                            windows=generated_windows,
                            skipped_ineligible=skipped_ineligible_trajectories,
                            started_at=started_at,
                        )
                    continue

                trajectory_output_path = per_trajectory_dir / f"{sanitize_filename(record['trajectory_id'])}.json"
                if args.resume and trajectory_output_path.exists():
                    payload = load_json(trajectory_output_path)
                else:
                    payload = generate_single_trajectory(
                        record=record,
                        args=args,
                        context_window=effective_context_window,
                    )
                    save_json(trajectory_output_path, payload)

                merged_writer.append_payload(payload)
                processed_trajectories += 1
                window_count = int(payload.get("window_count", 0))
                generated_windows += window_count
                if window_count > 0:
                    productive_trajectories += 1

                if idx % args.log_every == 0:
                    print_generate_progress(
                        scanned=idx,
                        eligible=processed_trajectories,
                        productive=productive_trajectories,
                        windows=generated_windows,
                        skipped_ineligible=skipped_ineligible_trajectories,
                        started_at=started_at,
                    )
        else:
            future_to_meta: Dict[Future[Dict[str, Any]], tuple[Dict[str, Any], Path]] = {}

            def consume_completed(block: bool) -> None:
                nonlocal processed_trajectories
                nonlocal productive_trajectories
                nonlocal generated_windows
                if not future_to_meta:
                    return

                timeout = None if block else 0
                done, _ = wait(
                    future_to_meta.keys(),
                    timeout=timeout,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    return

                for future in done:
                    record, trajectory_output_path = future_to_meta.pop(future)
                    payload = future.result()
                    save_json(trajectory_output_path, payload)
                    merged_writer.append_payload(payload)

                    processed_trajectories += 1
                    window_count = int(payload.get("window_count", 0))
                    generated_windows += window_count
                    if window_count > 0:
                        productive_trajectories += 1

            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                for idx, record in enumerate(iter_jsonl(normalized_path), start=1):
                    scanned_trajectories = idx
                    if (
                        args.max_trajectories is not None
                        and processed_trajectories + len(future_to_meta) >= args.max_trajectories
                    ):
                        break

                    if not resolve_record_eligibility(record, effective_context_window):
                        skipped_ineligible_trajectories += 1
                        if idx % args.log_every == 0:
                            print_generate_progress(
                                scanned=idx,
                                eligible=processed_trajectories,
                                productive=productive_trajectories,
                                windows=generated_windows,
                                skipped_ineligible=skipped_ineligible_trajectories,
                                started_at=started_at,
                                in_flight=len(future_to_meta),
                            )
                        continue

                    trajectory_output_path = per_trajectory_dir / f"{sanitize_filename(record['trajectory_id'])}.json"
                    if args.resume and trajectory_output_path.exists():
                        payload = load_json(trajectory_output_path)
                        merged_writer.append_payload(payload)
                        processed_trajectories += 1
                        window_count = int(payload.get("window_count", 0))
                        generated_windows += window_count
                        if window_count > 0:
                            productive_trajectories += 1
                    else:
                        future = executor.submit(
                            generate_single_trajectory,
                            record,
                            args,
                            effective_context_window,
                        )
                        future_to_meta[future] = (record, trajectory_output_path)

                    if len(future_to_meta) >= args.num_workers:
                        consume_completed(block=True)
                    else:
                        consume_completed(block=False)

                    if idx % args.log_every == 0:
                        print_generate_progress(
                            scanned=idx,
                            eligible=processed_trajectories,
                            productive=productive_trajectories,
                            windows=generated_windows,
                            skipped_ineligible=skipped_ineligible_trajectories,
                            started_at=started_at,
                            in_flight=len(future_to_meta),
                        )

                while future_to_meta:
                    consume_completed(block=True)

        merge_stats = {
            "total_trajectories": processed_trajectories,
            "trajectories_with_windows": productive_trajectories,
            "total_windows": generated_windows,
        }

    metadata = {
        "stage": "generate",
        "created_at": utc_now(),
        "output_dir": str(output_dir),
        "preprocessed_path": str(normalized_path),
        "per_trajectory_dir": str(per_trajectory_dir),
        "full_output_path": str(full_output_path),
        "sft_output_path": str(sft_output_path),
        "model": args.model,
        "base_url": args.base_url,
        "mock_summary": args.mock_summary,
        "context_window_requested": args.context_window,
        "context_window_effective": effective_context_window,
        "temperature": args.temperature,
        "max_response_tokens": args.max_response_tokens,
        "request_timeout_s": args.request_timeout_s,
        "max_retries": args.max_retries,
        "retry_sleep_s": args.retry_sleep_s,
        "resume": args.resume,
        "num_workers": args.num_workers,
        "scanned_trajectories": scanned_trajectories,
        "processed_trajectories": processed_trajectories,
        "productive_trajectories": productive_trajectories,
        "skipped_ineligible_trajectories": skipped_ineligible_trajectories,
        "generated_windows": generated_windows,
        "merged": merge_stats,
    }
    save_json(output_dir / "generate_meta.json", metadata)
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build memory-agent page-summary SFT data from OpenSeeker trajectories."
    )
    parser.add_argument(
        "--stage",
        choices=["preprocess", "generate", "all"],
        default="all",
        help="Which stage to run.",
    )
    parser.add_argument(
        "--input",
        default=str(Path(__file__).resolve().parents[2] / "data" / "OpenSeeker_dataset"),
        help="Input JSONL/Arrow file, directory, or glob pattern.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / f"memory_page_sft_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"),
        help="Output directory for all generated artifacts.",
    )
    parser.add_argument(
        "--preprocessed-path",
        default="",
        help="Path to normalized trajectory JSONL. Defaults to <output-dir>/normalized_trajectories.jsonl",
    )
    parser.add_argument(
        "--full-output-path",
        default="",
        help="Path to the merged full JSONL output. Defaults to <output-dir>/memory_page_summary_full.jsonl",
    )
    parser.add_argument(
        "--sft-output-path",
        default="",
        help="Path to the merged SFT JSONL output. Defaults to <output-dir>/memory_page_summary_sft.jsonl",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Skip the first N raw trajectories before preprocessing.",
    )
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
        help=(
            "Maximum number of trajectories that can produce at least one page-summary "
            "sample under the current context window."
        ),
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=32768,
        help="Input token budget used to trigger page flushing.",
    )
    parser.add_argument("--model", default="", help="Model name for the summary LLM.")
    parser.add_argument("--base-url", default="", help="OpenAI-compatible base URL.")
    parser.add_argument("--api-key", default="EMPTY", help="OpenAI-compatible API key.")
    parser.add_argument(
        "--mock-summary",
        action="store_true",
        help="Skip API calls and generate placeholder summaries for pipeline validation only.",
    )
    parser.add_argument(
        "--max-response-tokens",
        type=int,
        default=2048,
        help="Max completion tokens for each summary request.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature for the summary model. Matches memory_agent.py by default.",
    )
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        default=120.0,
        help="HTTP timeout for summary requests.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=6,
        help="Retry count for failed summary requests.",
    )
    parser.add_argument(
        "--retry-sleep-s",
        type=float,
        default=3.0,
        help="Sleep duration between retries.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip trajectories whose per-trajectory output already exists.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of trajectories to generate concurrently during the generate stage.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Print generation progress every N trajectories.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    if not args.preprocessed_path:
        args.preprocessed_path = str(output_dir / "normalized_trajectories.jsonl")
    if not args.full_output_path:
        args.full_output_path = str(output_dir / "memory_page_summary_full.jsonl")
    if not args.sft_output_path:
        args.sft_output_path = str(output_dir / "memory_page_summary_sft.jsonl")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        output_dir / "run_config.json",
        {
            "created_at": utc_now(),
            "argv": os.sys.argv,
            "args": vars(args),
            "memory_prompt": {
                "system": _BULLET_SYSTEM,
                "window_user_template": _WINDOW_SUMMARY_USER_TEMPLATE,
            },
            "context_manager_alignment": {
                "memory_section_marker": MEMORY_SECTION_MARKER,
                "truncation_notice_tag": TRUNCATION_NOTICE_TAG,
                "max_context_window_tokens_memory": MAX_CONTEXT_WINDOW_TOKENS,
            },
        },
    )

    if args.stage in {"preprocess", "all"}:
        preprocess_meta = preprocess_dataset(args)
        print(
            f"[Preprocess] wrote {preprocess_meta['stats']['total_written']} normalized trajectories "
            f"to {args.preprocessed_path}"
        )

    if args.stage in {"generate", "all"}:
        generate_meta = generate_dataset(args)
        print(
            f"[Generate] merged {generate_meta['merged']['total_windows']} windows into "
            f"{args.sft_output_path}"
        )


if __name__ == "__main__":
    main()
