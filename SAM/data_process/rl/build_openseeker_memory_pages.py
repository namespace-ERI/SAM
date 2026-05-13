#!/usr/bin/env python3
"""Build OpenSeeker memory-page data with OpenAI-compatible APIs.

This script replays the filtered OpenSeeker trajectories, summarizes each
64k-token window with the same prompt used by SAM's memory agent, and writes:

1. Page-summary training data aligned with the existing SFT format.
2. Final memory-augmented trajectories aligned with the memory-injected prompt
   shape used by `run_task_with_mem_v2.py`.

Differences from the earlier SFT page builder:
- The default input is the already filtered OpenSeeker correct-trajectory JSONL.
- The final under-budget live window is also summarized, so every trajectory
  ends with a fully materialized set of memory pages.
- Multiple API keys can be provided and used in parallel.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

try:
    import tiktoken
except ImportError:
    tiktoken = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

SAM_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_JSONL = Path(
    SAM_ROOT / "data_process" / "rl" / "rl_data" / "openseeker_correct_trajectories.jsonl"
)
DEFAULT_OUTPUT_ROOT = SAM_ROOT / "data_process" / "rl" / "outputs"
DEFAULT_REUSE_CACHE_DIR = Path(
    SAM_ROOT
    / "data_process"
    / "sft"
    / "outputs"
    / "memory_page_sft_20260403_170655"
)
DEFAULT_CONTEXT_WINDOW_TOKENS = 64 * 1024
DEFAULT_MAX_RETRIES = 5
DEFAULT_TIMEOUT = 600
DEFAULT_MAX_COMPLETION_TOKENS = 2048
DEFAULT_JOB_NAME = "openseeker_memory_pages"


# Prompt copied from SAM/inference/memory_agent.py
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


# Marker copied from SAM/inference/single_agent_react_with_mem_v2.py
MEMORY_SECTION_MARKER = (
    "\n\n"
    "## Exploration Memory\n"
    "Below is a high-level summary of your earlier exploration windows, organized by pages. "
    "Earlier live context have been removed to fit the context window, "
    "but these page summaries tell you what was explored before.\n"
    "If you need to rely on past exploration content or inspect its details, you must use the memory tool to confirm it. \n"
)

TRUNCATION_NOTICE_TAG = "[Context Window Notice]"
class RoughEncoder:
    def encode(self, text: str) -> List[int]:
        text = text or ""
        approx_tokens = max(1, len(text) // 4) if text else 0
        return list(range(approx_tokens))


def get_encoder():
    if tiktoken is None:
        print(
            "[Warning] `tiktoken` is not installed. Falling back to a rough token estimator. "
            "Install `tiktoken` for exact 64k window alignment."
        )
        return RoughEncoder()
    return tiktoken.get_encoding("cl100k_base")


ENCODER = get_encoder()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_whitespace(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def slugify_name(text: Any) -> str:
    value = normalize_whitespace(text).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return value or DEFAULT_JOB_NAME


def normalize_question_key(question: Any, answer: Any = None) -> str:
    question_text = normalize_whitespace(question)
    question_text = question_text.lower()
    answer_text = normalize_whitespace(answer)
    answer_text = answer_text.lower()
    return f"{question_text}\n###ANSWER###\n{answer_text}"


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


def count_text_tokens(text: str) -> int:
    return len(ENCODER.encode(text or ""))


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def flush_and_fsync(file_obj: Any) -> None:
    file_obj.flush()
    os.fsync(file_obj.fileno())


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


def count_jsonl_records(path: Path, limit: int = 0) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            count += 1
            if limit > 0 and count >= limit:
                break
    return count


def split_csv_values(items: Optional[Sequence[str]]) -> List[str]:
    values: List[str] = []
    for item in items or []:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                values.append(part)
    return values


def parse_response_text(response: Any) -> str:
    if response is None:
        return ""
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    choices = getattr(response, "choices", None) or []
    if choices:
        message = getattr(choices[0], "message", None)
        if message is None and isinstance(choices[0], dict):
            message = choices[0].get("message")
        content = getattr(message, "content", None) if message is not None else None
        if content is None and isinstance(message, dict):
            content = message.get("content")

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content") or ""
                else:
                    text = getattr(item, "text", None) or getattr(item, "content", None) or str(item)
                if text:
                    parts.append(str(text))
            return "\n".join(parts).strip()
    return str(response)


def strip_thinking(raw: str) -> str:
    text = (raw or "").strip()
    lower = text.lower()
    end_tag = "</think>"
    if end_tag in lower:
        idx = lower.rfind(end_tag)
        after = text[idx + len(end_tag) :].strip()
        if after:
            return after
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
            "token_count": count_text_tokens(wrapped_raw),
            "entry_count": 1,
        }
    )
    return page_num


def build_truncation_notice(state: Dict[str, Any]) -> str:
    dropped_windows = int(state.get("dropped_windows", 0))
    if dropped_windows <= 0:
        return ""
    return (
        "To fit the context window, earlier exploration windows were truncated and saved "
        "into Exploration Memory pages. Use the `memory` tool to retrieve them when needed."
    )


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


def record_to_trajectory_id(record: Dict[str, Any]) -> str:
    existing = str(record.get("trajectory_id", "")).strip()
    if existing:
        return existing
    source_path = Path(str(record.get("source_arrow_path", "unknown_source")))
    row_idx = int(record.get("source_row_idx", 0))
    return f"{source_path.stem}__line_{row_idx:06d}"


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
            "flush_reason": sample.get("flush_reason"),
        },
    }


@dataclass
class EndpointConfig:
    base_url: Optional[str]
    api_key: str
    endpoint_index: int


@dataclass
class CachedTrajectoryState:
    question_key: str
    cache_path: str
    samples: List[Dict[str, Any]]
    cursor: int = 0
    disabled: bool = False
    mismatch_count: int = 0

    def try_reuse(self, raw_window: str, context_window: int) -> Optional[Dict[str, Any]]:
        if self.disabled:
            return None
        if self.cursor >= len(self.samples):
            return None

        sample = self.samples[self.cursor]
        sample_context_window = int(sample.get("context_window") or 0)
        if sample_context_window != int(context_window):
            self.disabled = True
            self.mismatch_count += 1
            return None

        sample_raw_window = (sample.get("raw_window") or "").strip()
        if sample_raw_window != raw_window.strip():
            self.disabled = True
            self.mismatch_count += 1
            return None

        self.cursor += 1
        return {
            "summary": sample.get("summary") or "Explored a new direction",
            "raw_response": sample.get("raw_response") or sample.get("summary") or "",
            "attempts": int(sample.get("llm_attempts") or 0),
            "errors": sample.get("llm_errors") or [],
            "endpoint_index": "cache",
            "model": sample.get("summary_model") or "cache_reuse",
            "summary_source": "cache",
            "reuse_window_id": sample.get("window_id"),
            "reuse_cache_path": self.cache_path,
        }


class ReuseCache:
    def __init__(
        self,
        *,
        cache_dir: Path,
        covered_question_keys: set[str],
        page_cache_paths: Dict[str, Path],
    ) -> None:
        self.cache_dir = cache_dir
        self.covered_question_keys = covered_question_keys
        self.page_cache_paths = page_cache_paths

    @property
    def covered_question_count(self) -> int:
        return len(self.covered_question_keys)

    @property
    def page_cache_question_count(self) -> int:
        return len(self.page_cache_paths)

    @classmethod
    def load(cls, cache_dir: Path) -> "ReuseCache":
        normalized_path = cache_dir / "normalized_trajectories.jsonl"
        per_trajectory_dir = cache_dir / "per_trajectory"
        if not normalized_path.exists():
            raise FileNotFoundError(f"Missing normalized cache file: {normalized_path}")
        if not per_trajectory_dir.exists():
            raise FileNotFoundError(f"Missing per_trajectory cache dir: {per_trajectory_dir}")

        covered_question_keys: set[str] = set()
        page_cache_paths: Dict[str, Path] = {}
        for record in iter_jsonl(normalized_path):
            if record.get("trajectory_correctness") != "Correct":
                continue
            question_key = normalize_question_key(record.get("question"), record.get("answer"))
            covered_question_keys.add(question_key)
            trajectory_id = str(record.get("trajectory_id") or "").strip()
            if not trajectory_id:
                continue
            cache_path = per_trajectory_dir / f"{trajectory_id}.json"
            if cache_path.exists() and question_key not in page_cache_paths:
                page_cache_paths[question_key] = cache_path

        return cls(
            cache_dir=cache_dir,
            covered_question_keys=covered_question_keys,
            page_cache_paths=page_cache_paths,
        )

    def covers_record(self, record: Dict[str, Any]) -> bool:
        key = normalize_question_key(record.get("question"), record.get("answer"))
        return key in self.covered_question_keys

    def get_cached_state(
        self,
        record: Dict[str, Any],
        *,
        context_window: int,
    ) -> Optional[CachedTrajectoryState]:
        if int(context_window) != DEFAULT_CONTEXT_WINDOW_TOKENS:
            return None
        key = normalize_question_key(record.get("question"), record.get("answer"))
        cache_path = self.page_cache_paths.get(key)
        if cache_path is None:
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        samples = sorted(
            payload.get("samples", []),
            key=lambda item: int(item.get("window_index") or 0),
        )
        return CachedTrajectoryState(
            question_key=key,
            cache_path=str(cache_path),
            samples=samples,
        )


class OpenAIWindowSummaryCaller:
    def __init__(
        self,
        *,
        endpoint: EndpointConfig,
        model: str,
        timeout: float,
        max_retries: int,
        max_completion_tokens: int,
        temperature: float,
    ) -> None:
        if OpenAI is None:
            raise ImportError(
                "The `openai` package is required to call the summarization API. "
                "Please install it in the current environment."
            )
        self.endpoint = endpoint
        self.model = model
        self.max_retries = max(1, int(max_retries))
        self.max_completion_tokens = max(1, int(max_completion_tokens))
        self.temperature = float(temperature)
        kwargs: Dict[str, Any] = {"api_key": endpoint.api_key, "timeout": timeout}
        if endpoint.base_url:
            kwargs["base_url"] = endpoint.base_url
        self.client = OpenAI(**kwargs)

    def summarize_window(self, raw_window: str) -> Dict[str, Any]:
        errors: List[str] = []
        prompt_user = _WINDOW_SUMMARY_USER_TEMPLATE.format(
            window_content=raw_window or "[Empty window]",
        )
        messages = [
            {"role": "system", "content": _BULLET_SYSTEM},
            {"role": "user", "content": prompt_user},
        ]

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_completion_tokens,
                )
                raw_response = parse_response_text(response)
                summary = parse_summary(raw_response)
                return {
                    "summary": summary,
                    "raw_response": raw_response,
                    "attempts": attempt,
                    "errors": errors,
                    "endpoint_index": self.endpoint.endpoint_index,
                    "model": self.model,
                    "summary_source": "api",
                    "reuse_window_id": None,
                    "reuse_cache_path": None,
                }
            except Exception as exc:
                errors.append(f"attempt_{attempt}: {exc}")
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** (attempt - 1), 8))

        raise RuntimeError(
            f"Failed to summarize window after {self.max_retries} attempts "
            f"on endpoint {self.endpoint.endpoint_index}: {' | '.join(errors)}"
        )


class SummaryCallerPool:
    def __init__(self, callers: Sequence[OpenAIWindowSummaryCaller]) -> None:
        if not callers:
            raise ValueError("At least one caller is required")
        self._queue: "queue.Queue[OpenAIWindowSummaryCaller]" = queue.Queue()
        for caller in callers:
            self._queue.put(caller)

    def acquire(self) -> OpenAIWindowSummaryCaller:
        return self._queue.get()

    def release(self, caller: OpenAIWindowSummaryCaller) -> None:
        self._queue.put(caller)


class IncrementalOutputWriter:
    def __init__(
        self,
        *,
        output_dir: Path,
        full_output_path: Path,
        sft_output_path: Path,
        augmented_output_path: Path,
        resume: bool,
    ) -> None:
        self.output_dir = output_dir
        self.full_output_path = full_output_path
        self.sft_output_path = sft_output_path
        self.augmented_output_path = augmented_output_path
        self.progress_path = output_dir / "processed_trajectory_ids.txt"
        self._lock = threading.Lock()

        for path in [
            self.full_output_path,
            self.sft_output_path,
            self.augmented_output_path,
            self.progress_path,
        ]:
            ensure_parent(path)

        if not resume:
            for path in [
                self.full_output_path,
                self.sft_output_path,
                self.augmented_output_path,
                self.progress_path,
            ]:
                if path.exists():
                    path.unlink()

        self.processed_ids = self._load_processed_ids()
        self.full_f = self.full_output_path.open("a", encoding="utf-8")
        self.sft_f = self.sft_output_path.open("a", encoding="utf-8")
        self.augmented_f = self.augmented_output_path.open("a", encoding="utf-8")
        self.progress_f = self.progress_path.open("a", encoding="utf-8")

    def _load_processed_ids(self) -> set[str]:
        ids: set[str] = set()
        if self.progress_path.exists():
            with self.progress_path.open("r", encoding="utf-8") as f:
                for line in f:
                    item = line.strip()
                    if item:
                        ids.add(item)
        return ids

    def has_trajectory(self, trajectory_id: str) -> bool:
        with self._lock:
            return trajectory_id in self.processed_ids

    def append_payload(self, payload: Dict[str, Any]) -> bool:
        trajectory_id = payload["trajectory_id"]
        with self._lock:
            if trajectory_id in self.processed_ids:
                return False

            for sample in payload.get("samples", []):
                self.full_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                self.sft_f.write(json.dumps(sample_to_sft_record(sample), ensure_ascii=False) + "\n")
            self.augmented_f.write(json.dumps(payload["augmented_record"], ensure_ascii=False) + "\n")
            self.progress_f.write(f"{trajectory_id}\n")

            flush_and_fsync(self.full_f)
            flush_and_fsync(self.sft_f)
            flush_and_fsync(self.augmented_f)
            flush_and_fsync(self.progress_f)

            self.processed_ids.add(trajectory_id)
            return True

    def close(self) -> None:
        for file_obj in [self.full_f, self.sft_f, self.augmented_f, self.progress_f]:
            file_obj.close()

    def __enter__(self) -> "IncrementalOutputWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def build_page_sample(
    *,
    record: Dict[str, Any],
    trajectory_id: str,
    page_num: int,
    assistant_turn: int,
    message_index: int,
    context_window: int,
    raw_window: str,
    input_token_count_before: int,
    input_token_count_after: int,
    state: Dict[str, Any],
    summary_result: Dict[str, Any],
    flush_reason: str,
    window_message_count: int,
) -> Dict[str, Any]:
    prompt_user = _WINDOW_SUMMARY_USER_TEMPLATE.format(
        window_content=raw_window or "[Empty window]",
    )
    return {
        "window_id": f"{trajectory_id}__page_{page_num:03d}",
        "trajectory_id": trajectory_id,
        "source_file": record.get("source_arrow_path", ""),
        "source_line": record.get("source_row_idx", -1),
        "window_index": page_num,
        "trigger_assistant_turn": assistant_turn,
        "trigger_message_index": message_index,
        "context_window": context_window,
        "question": record.get("question", ""),
        "answer": record.get("answer", ""),
        "trajectory_correctness": record.get("trajectory_correctness"),
        "number_of_tool_calls": record.get("number_of_tool_calls"),
        "window_message_count": window_message_count,
        "window_char_count": len(raw_window),
        "window_token_count": count_text_tokens(raw_window),
        "input_token_count_before_flush": input_token_count_before,
        "input_token_count_after_flush": input_token_count_after,
        "still_over_budget_after_flush": input_token_count_after > context_window if context_window > 0 else False,
        "raw_window": raw_window,
        "summary": summary_result["summary"],
        "raw_response": summary_result["raw_response"],
        "llm_attempts": summary_result["attempts"],
        "llm_errors": summary_result["errors"],
        "summary_model": summary_result["model"],
        "summary_endpoint_index": summary_result["endpoint_index"],
        "summary_source": summary_result.get("summary_source", "api"),
        "reuse_window_id": summary_result.get("reuse_window_id"),
        "reuse_cache_path": summary_result.get("reuse_cache_path"),
        "prompt_system": _BULLET_SYSTEM,
        "prompt_user": prompt_user,
        "shared_memory_after": state["shared_memory"],
        "flush_reason": flush_reason,
        "messages": [
            {"role": "system", "content": _BULLET_SYSTEM},
            {"role": "user", "content": prompt_user},
            {"role": "assistant", "content": summary_result["summary"]},
        ],
    }


def process_window_flush(
    *,
    record: Dict[str, Any],
    trajectory_id: str,
    state: Dict[str, Any],
    working_messages: List[Dict[str, Any]],
    caller: OpenAIWindowSummaryCaller,
    cached_state: Optional[CachedTrajectoryState],
    assistant_turn: int,
    message_index: int,
    context_window: int,
    flush_reason: str,
) -> tuple[List[Dict[str, Any]], Dict[str, Any], Optional[Dict[str, Any]]]:
    protected = keep_only_system_and_first_user(working_messages)
    window_messages = extract_live_window_messages(working_messages)
    if not window_messages:
        return protected, state, None

    raw_window = serialize_window_messages(window_messages)
    summary_result = None
    if cached_state is not None:
        summary_result = cached_state.try_reuse(raw_window=raw_window, context_window=context_window)
    if summary_result is None:
        summary_result = caller.summarize_window(raw_window=raw_window)

    state["round"] = int(state.get("round", 0)) + 1
    page_num = append_window_page(
        state=state,
        raw_window=raw_window,
        summary=summary_result["summary"],
    )
    state["dropped_windows"] = int(state.get("dropped_windows", 0)) + 1
    state["shared_memory"] = build_shared_memory_for_window_pages(state["memory_pages"])

    updated_messages = copy.deepcopy(protected)
    sample = build_page_sample(
        record=record,
        trajectory_id=trajectory_id,
        page_num=page_num,
        assistant_turn=assistant_turn,
        message_index=message_index,
        context_window=context_window,
        raw_window=raw_window,
        input_token_count_before=count_tokens(working_messages),
        input_token_count_after=0,
        state=state,
        summary_result=summary_result,
        flush_reason=flush_reason,
        window_message_count=len(window_messages),
    )
    return updated_messages, state, sample


def finalize_trajectory(
    *,
    record: Dict[str, Any],
    trajectory_id: str,
    state: Dict[str, Any],
    current_messages: List[Dict[str, Any]],
    original_user_content: Optional[str],
    caller: OpenAIWindowSummaryCaller,
    cached_state: Optional[CachedTrajectoryState],
    assistant_turn: int,
    context_window: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[str]]:
    working_messages = copy.deepcopy(current_messages)
    original_user_content = sync_first_user_message(
        working_messages,
        state,
        original_user_content,
    )
    if not extract_live_window_messages(working_messages):
        final_messages = keep_only_system_and_first_user(working_messages)
        final_messages_copy = copy.deepcopy(final_messages)
        original_user_content = sync_first_user_message(
            final_messages_copy,
            state,
            original_user_content,
        )
        return final_messages_copy, state["memory_pages"], None, original_user_content

    compacted_messages, state, sample = process_window_flush(
        record=record,
        trajectory_id=trajectory_id,
        state=state,
        working_messages=working_messages,
        caller=caller,
        cached_state=cached_state,
        assistant_turn=assistant_turn,
        message_index=max(0, len(record.get("trajectory", [])) - 1),
        context_window=context_window,
        flush_reason="finalize",
    )
    original_user_content = sync_first_user_message(
        compacted_messages,
        state,
        original_user_content,
    )
    input_token_count_after = count_tokens(compacted_messages)
    if sample is not None:
        sample["window_message_count"] = len(extract_live_window_messages(working_messages))
        sample["input_token_count_after_flush"] = input_token_count_after
        sample["still_over_budget_after_flush"] = (
            input_token_count_after > context_window if context_window > 0 else False
        )
    return compacted_messages, state["memory_pages"], sample, original_user_content


def build_augmented_record(
    *,
    record: Dict[str, Any],
    trajectory_id: str,
    context_window: int,
    state: Dict[str, Any],
    final_messages: List[Dict[str, Any]],
    original_user_content: Optional[str],
    reused_summary_windows: int,
    api_summary_windows: int,
    reuse_cache_covered_question: bool,
    reuse_cache_path: Optional[str],
    reuse_cache_mismatch_count: int,
) -> Dict[str, Any]:
    return {
        "trajectory_id": trajectory_id,
        "dataset": record.get("dataset", "OpenSeeker"),
        "question": record.get("question", ""),
        "answer": record.get("answer", ""),
        "trajectory_correctness": record.get("trajectory_correctness"),
        "number_of_tool_calls": record.get("number_of_tool_calls"),
        "assistant_turns": record.get("assistant_turns"),
        "context_window": context_window,
        "memory_page_count": len(state["memory_pages"]),
        "shared_memory": state.get("shared_memory", ""),
        "truncation_notice": state.get("truncation_notice", ""),
        "reused_summary_windows": reused_summary_windows,
        "api_summary_windows": api_summary_windows,
        "reuse_cache_covered_question": reuse_cache_covered_question,
        "reuse_cache_path": reuse_cache_path,
        "reuse_cache_mismatch_count": reuse_cache_mismatch_count,
        "original_first_user_content": original_user_content or "",
        "memory_pages": copy.deepcopy(state["memory_pages"]),
        "messages": copy.deepcopy(final_messages),
        "trajectory_with_memory": copy.deepcopy(final_messages),
        "source_file": record.get("source_arrow_path", ""),
        "source_line": record.get("source_row_idx", -1),
        "created_at": utc_now(),
    }


def replay_trajectory(
    *,
    record: Dict[str, Any],
    caller: OpenAIWindowSummaryCaller,
    context_window: int,
    reuse_cache: Optional[ReuseCache],
) -> Dict[str, Any]:
    trajectory = record.get("trajectory") or []
    trajectory_id = record_to_trajectory_id(record)
    cached_state = reuse_cache.get_cached_state(record, context_window=context_window) if reuse_cache else None
    reuse_cache_covered_question = reuse_cache.covers_record(record) if reuse_cache else False
    state: Dict[str, Any] = {
        "round": 0,
        "shared_memory": "",
        "memory_pages": [],
        "dropped_windows": 0,
        "truncation_notice": "",
    }

    current_messages: List[Dict[str, Any]] = []
    original_user_content: Optional[str] = None
    samples: List[Dict[str, Any]] = []
    assistant_turn = 0
    reused_summary_windows = 0
    api_summary_windows = 0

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
                working_messages, state, sample = process_window_flush(
                    record=record,
                    trajectory_id=trajectory_id,
                    state=state,
                    working_messages=working_messages,
                    caller=caller,
                    cached_state=cached_state,
                    assistant_turn=assistant_turn,
                    message_index=message_index,
                    context_window=context_window,
                    flush_reason="overflow",
                )
                original_user_content = sync_first_user_message(
                    working_messages,
                    state,
                    original_user_content,
                )
                input_token_count_after = count_tokens(working_messages)
                if sample is not None:
                    sample["window_message_count"] = len(extract_live_window_messages(copy.deepcopy(current_messages)))
                    sample["input_token_count_before_flush"] = input_token_count_before
                    sample["input_token_count_after_flush"] = input_token_count_after
                    sample["still_over_budget_after_flush"] = (
                        input_token_count_after > context_window if context_window > 0 else False
                    )
                    if sample.get("summary_source") == "cache":
                        reused_summary_windows += 1
                    else:
                        api_summary_windows += 1
                    samples.append(sample)
            current_messages = working_messages

        current_messages.append(msg_copy)

    final_messages, _, final_sample, original_user_content = finalize_trajectory(
        record=record,
        trajectory_id=trajectory_id,
        state=state,
        current_messages=current_messages,
        original_user_content=original_user_content,
        caller=caller,
        cached_state=cached_state,
        assistant_turn=assistant_turn,
        context_window=context_window,
    )
    if final_sample is not None:
        if final_sample.get("summary_source") == "cache":
            reused_summary_windows += 1
        else:
            api_summary_windows += 1
        samples.append(final_sample)

    augmented_record = build_augmented_record(
        record=record,
        trajectory_id=trajectory_id,
        context_window=context_window,
        state=state,
        final_messages=final_messages,
        original_user_content=original_user_content,
        reused_summary_windows=reused_summary_windows,
        api_summary_windows=api_summary_windows,
        reuse_cache_covered_question=reuse_cache_covered_question,
        reuse_cache_path=cached_state.cache_path if cached_state is not None else None,
        reuse_cache_mismatch_count=cached_state.mismatch_count if cached_state is not None else 0,
    )
    return {
        "trajectory_id": trajectory_id,
        "samples": samples,
        "augmented_record": augmented_record,
        "reused_summary_windows": reused_summary_windows,
        "api_summary_windows": api_summary_windows,
        "reuse_cache_covered_question": reuse_cache_covered_question,
        "reuse_cache_hit": cached_state is not None,
        "reuse_cache_mismatch_count": cached_state.mismatch_count if cached_state is not None else 0,
    }


def run_one_record(
    *,
    record: Dict[str, Any],
    caller_pool: SummaryCallerPool,
    context_window: int,
    reuse_cache: Optional[ReuseCache],
) -> Dict[str, Any]:
    caller = caller_pool.acquire()
    try:
        return replay_trajectory(
            record=record,
            caller=caller,
            context_window=context_window,
            reuse_cache=reuse_cache,
        )
    finally:
        caller_pool.release(caller)


def build_endpoints(base_urls: Sequence[str], api_keys: Sequence[str]) -> List[EndpointConfig]:
    if not api_keys:
        raise ValueError("At least one API key is required")
    if not base_urls:
        base_urls = [""]

    if len(base_urls) == 1 and len(api_keys) >= 1:
        return [
            EndpointConfig(base_url=base_urls[0] or None, api_key=api_key, endpoint_index=i)
            for i, api_key in enumerate(api_keys)
        ]
    if len(api_keys) == 1 and len(base_urls) >= 1:
        return [
            EndpointConfig(base_url=base_url or None, api_key=api_keys[0], endpoint_index=i)
            for i, base_url in enumerate(base_urls)
        ]
    if len(base_urls) != len(api_keys):
        raise ValueError(
            f"base_url count ({len(base_urls)}) must be 1, match api_key count ({len(api_keys)}), "
            "or api_key count must be 1."
        )
    return [
        EndpointConfig(base_url=base_url or None, api_key=api_key, endpoint_index=i)
        for i, (base_url, api_key) in enumerate(zip(base_urls, api_keys))
    ]


def default_output_dir(job_name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_ROOT / f"{slugify_name(job_name)}_{stamp}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--job-name",
        type=str,
        default=DEFAULT_JOB_NAME,
        help="Short name used in default output dir and progress display.",
    )
    parser.add_argument("--model", required=True, help="Model name for page summarization.")
    parser.add_argument(
        "--base-url",
        action="append",
        default=[],
        help="OpenAI-compatible base URL. Can be repeated or comma-separated.",
    )
    parser.add_argument(
        "--api-key",
        action="append",
        default=[],
        help="OpenAI-compatible API key. Can be repeated or comma-separated.",
    )
    parser.add_argument(
        "--window-size",
        "--context-window",
        dest="window_size",
        type=int,
        default=DEFAULT_CONTEXT_WINDOW_TOKENS,
        help="Token budget used to trigger page flushing / summary generation.",
    )
    parser.add_argument("--max-trajectories", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reuse-cache-dir",
        type=Path,
        default=DEFAULT_REUSE_CACHE_DIR,
        help=(
            "Existing memory-page cache directory to reuse when window_size matches 64k. "
            "Expected to contain normalized_trajectories.jsonl and per_trajectory/."
        ),
    )
    parser.add_argument(
        "--disable-reuse-cache",
        action="store_true",
        help="Ignore any existing cached page summaries and always call the API.",
    )
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser.parse_args()


def print_progress(
    *,
    job_name: str,
    submitted: int,
    completed: int,
    skipped_existing: int,
    windows: int,
    reused_windows: int,
    api_windows: int,
    cache_covered_questions: int,
    cache_hits: int,
    in_flight: int,
    started_at: float,
) -> None:
    elapsed = time.time() - started_at
    print(
        f"[{job_name}] submitted={submitted} completed={completed} "
        f"skipped_existing={skipped_existing} windows={windows} "
        f"reused_windows={reused_windows} api_windows={api_windows} "
        f"cache_covered_questions={cache_covered_questions} cache_hits={cache_hits} "
        f"in_flight={in_flight} "
        f"elapsed={elapsed:.1f}s"
    )


class ProgressDisplay:
    def __init__(self, *, total: int, enabled: bool, desc: str, job_name: str) -> None:
        self.total = max(0, int(total))
        self.enabled = bool(enabled and tqdm is not None)
        self.job_name = job_name
        self.bar = None
        if self.enabled:
            self.bar = tqdm(
                total=self.total,
                desc=desc,
                unit="traj",
                dynamic_ncols=True,
                smoothing=0.05,
            )

    def advance(
        self,
        *,
        advance: int,
        submitted: int,
        completed: int,
        skipped_existing: int,
        windows: int,
        reused_windows: int,
        api_windows: int,
        cache_covered_questions: int,
        cache_hits: int,
        in_flight: int,
        started_at: float,
    ) -> None:
        if self.bar is not None:
            if advance:
                self.bar.update(advance)
            self.bar.set_postfix(
                completed=completed,
                skipped=skipped_existing,
                windows=windows,
                reused=reused_windows,
                api=api_windows,
                covered=cache_covered_questions,
                hits=cache_hits,
                in_flight=in_flight,
            )
            return

        print_progress(
            job_name=self.job_name,
            submitted=submitted,
            completed=completed,
            skipped_existing=skipped_existing,
            windows=windows,
            reused_windows=reused_windows,
            api_windows=api_windows,
            cache_covered_questions=cache_covered_questions,
            cache_hits=cache_hits,
            in_flight=in_flight,
            started_at=started_at,
        )

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()


def main() -> None:
    args = parse_args()
    job_name = slugify_name(args.job_name)
    progress_desc = " ".join(part.capitalize() for part in job_name.split("_")) or "Memory Pages"
    output_dir = args.output_dir or default_output_dir(job_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_record_count = count_jsonl_records(args.input_jsonl, limit=args.max_trajectories)

    base_urls = split_csv_values(args.base_url)
    api_keys = split_csv_values(args.api_key)
    if not api_keys:
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            api_keys = [env_key]
    if not base_urls:
        env_base = os.environ.get("OPENAI_BASE_URL", "").strip()
        if env_base:
            base_urls = [env_base]

    endpoints = build_endpoints(base_urls, api_keys)
    workers = max(1, args.workers or len(endpoints))
    reuse_cache: Optional[ReuseCache] = None
    reuse_cache_status = "disabled"
    reuse_cache_reason = ""
    if args.disable_reuse_cache:
        reuse_cache_reason = "disabled_by_flag"
    elif int(args.window_size) != DEFAULT_CONTEXT_WINDOW_TOKENS:
        reuse_cache_reason = (
            f"window_size_{args.window_size}_does_not_match_cached_{DEFAULT_CONTEXT_WINDOW_TOKENS}"
        )
    elif not args.reuse_cache_dir.exists():
        reuse_cache_reason = f"cache_dir_not_found:{args.reuse_cache_dir}"
    else:
        reuse_cache = ReuseCache.load(args.reuse_cache_dir)
        reuse_cache_status = "enabled"

    callers = [
        OpenAIWindowSummaryCaller(
            endpoint=endpoint,
            model=args.model,
            timeout=args.timeout,
            max_retries=args.max_retries,
            max_completion_tokens=args.max_completion_tokens,
            temperature=args.temperature,
        )
        for endpoint in endpoints
    ]
    caller_pool = SummaryCallerPool(callers)

    full_output_path = output_dir / "memory_page_summary_full.jsonl"
    sft_output_path = output_dir / "memory_page_summary_sft.jsonl"
    augmented_output_path = output_dir / "memory_augmented_trajectories.jsonl"
    config_path = output_dir / "run_config.json"

    save_json(
        config_path,
        {
            "created_at": utc_now(),
            "input_jsonl": str(args.input_jsonl),
            "input_record_count": input_record_count,
            "output_dir": str(output_dir),
            "job_name": job_name,
            "progress_desc": progress_desc,
            "model": args.model,
            "base_urls": [endpoint.base_url or "" for endpoint in endpoints],
            "api_key_count": len(api_keys),
            "endpoint_count": len(endpoints),
            "workers": workers,
            "window_size": args.window_size,
            "tqdm_enabled": tqdm is not None,
            "reuse_cache_status": reuse_cache_status,
            "reuse_cache_dir": str(args.reuse_cache_dir),
            "reuse_cache_reason": reuse_cache_reason,
            "reuse_cache_covered_questions": reuse_cache.covered_question_count if reuse_cache else 0,
            "reuse_cache_page_cached_questions": reuse_cache.page_cache_question_count if reuse_cache else 0,
            "max_trajectories": args.max_trajectories,
            "resume": args.resume,
            "max_retries": args.max_retries,
            "timeout": args.timeout,
            "max_completion_tokens": args.max_completion_tokens,
            "temperature": args.temperature,
            "prompt_system": _BULLET_SYSTEM,
            "prompt_user_template": _WINDOW_SUMMARY_USER_TEMPLATE,
            "memory_section_marker": MEMORY_SECTION_MARKER,
        },
    )

    started_at = time.time()
    submitted = 0
    completed = 0
    skipped_existing = 0
    windows = 0
    reused_windows = 0
    api_windows = 0
    cache_covered_questions = 0
    cache_hits = 0
    reuse_cache_mismatches = 0
    progress = ProgressDisplay(
        total=input_record_count,
        enabled=True,
        desc=progress_desc,
        job_name=job_name,
    )

    try:
        with IncrementalOutputWriter(
            output_dir=output_dir,
            full_output_path=full_output_path,
            sft_output_path=sft_output_path,
            augmented_output_path=augmented_output_path,
            resume=args.resume,
        ) as writer:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                in_flight: Dict[Future, str] = {}

                def drain(wait_for_all: bool) -> None:
                    nonlocal completed, windows, reused_windows, api_windows
                    nonlocal cache_covered_questions, cache_hits, reuse_cache_mismatches
                    if not in_flight:
                        return
                    done, _ = wait(
                        list(in_flight.keys()),
                        return_when=ALL_COMPLETED if wait_for_all else FIRST_COMPLETED,
                    )
                    for future in done:
                        trajectory_id = in_flight.pop(future)
                        payload = future.result()
                        if writer.append_payload(payload):
                            completed += 1
                            windows += len(payload.get("samples", []))
                            reused_windows += int(payload.get("reused_summary_windows") or 0)
                            api_windows += int(payload.get("api_summary_windows") or 0)
                            cache_covered_questions += int(
                                1 if payload.get("reuse_cache_covered_question") else 0
                            )
                            cache_hits += int(1 if payload.get("reuse_cache_hit") else 0)
                            reuse_cache_mismatches += int(payload.get("reuse_cache_mismatch_count") or 0)
                        progress.advance(
                            advance=1,
                            submitted=submitted,
                            completed=completed,
                            skipped_existing=skipped_existing,
                            windows=windows,
                            reused_windows=reused_windows,
                            api_windows=api_windows,
                            cache_covered_questions=cache_covered_questions,
                            cache_hits=cache_hits,
                            in_flight=len(in_flight),
                            started_at=started_at,
                        )

                seen_records = 0
                for record in iter_jsonl(args.input_jsonl):
                    seen_records += 1
                    trajectory_id = record_to_trajectory_id(record)
                    if writer.has_trajectory(trajectory_id):
                        skipped_existing += 1
                        progress.advance(
                            advance=1,
                            submitted=submitted,
                            completed=completed,
                            skipped_existing=skipped_existing,
                            windows=windows,
                            reused_windows=reused_windows,
                            api_windows=api_windows,
                            cache_covered_questions=cache_covered_questions,
                            cache_hits=cache_hits,
                            in_flight=len(in_flight),
                            started_at=started_at,
                        )
                    else:
                        future = executor.submit(
                            run_one_record,
                            record=record,
                            caller_pool=caller_pool,
                            context_window=args.window_size,
                            reuse_cache=reuse_cache,
                        )
                        in_flight[future] = trajectory_id
                        submitted += 1

                    if args.max_trajectories > 0 and seen_records >= args.max_trajectories:
                        break

                    if len(in_flight) >= workers:
                        drain(wait_for_all=False)

                drain(wait_for_all=True)
    finally:
        progress.close()

    summary = {
        "created_at": utc_now(),
        "input_jsonl": str(args.input_jsonl),
        "input_record_count": input_record_count,
        "output_dir": str(output_dir),
        "job_name": job_name,
        "progress_desc": progress_desc,
        "memory_page_summary_full": str(full_output_path),
        "memory_page_summary_sft": str(sft_output_path),
        "memory_augmented_trajectories": str(augmented_output_path),
        "submitted_trajectories": submitted,
        "completed_trajectories": completed,
        "skipped_existing": skipped_existing,
        "generated_windows": windows,
        "reused_summary_windows": reused_windows,
        "api_summary_windows": api_windows,
        "reuse_cache_status": reuse_cache_status,
        "reuse_cache_reason": reuse_cache_reason,
        "reuse_cache_dir": str(args.reuse_cache_dir),
        "reuse_cache_covered_questions_seen": cache_covered_questions,
        "reuse_cache_hits": cache_hits,
        "reuse_cache_mismatches": reuse_cache_mismatches,
        "reuse_cache_total_covered_questions": reuse_cache.covered_question_count if reuse_cache else 0,
        "reuse_cache_total_page_cached_questions": reuse_cache.page_cache_question_count if reuse_cache else 0,
        "workers": workers,
        "endpoint_count": len(endpoints),
        "window_size": args.window_size,
        "tqdm_enabled": tqdm is not None,
        "elapsed_seconds": time.time() - started_at,
    }
    save_json(output_dir / "generate_meta.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
