#!/usr/bin/env python3
"""Collect teacher episodes for consult-focused RL.

Pipeline per trajectory:
1. Use a strong planner model to choose `pages` + `goal`.
2. Use a strong consult model to replay `consult_pages` over the selected pages.
3. Use a strong answerer / verifier model to answer the original question from the
   consulted summary only.
4. Save every episode, marking whether the final answer matches the gold answer.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from consult_rl_utils import (
    DEFAULT_PREVIOUS_SUMMARY,
    answers_match,
    build_answerer_messages,
    build_consult_messages,
    build_planner_messages,
    extract_final_answer_from_response,
    iter_jsonl,
    load_processed_ids,
    parse_json_object_from_text,
    parse_response_text,
    parse_summary,
    split_csv_values,
    utc_now,
)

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


@dataclass(frozen=True)
class EndpointConfig:
    base_url: Optional[str]
    api_key: str
    endpoint_index: int


class OpenAIChatPool:
    def __init__(
        self,
        *,
        name: str,
        model: str,
        endpoints: Sequence[EndpointConfig],
        temperature: float,
        max_completion_tokens: int,
        timeout: float,
        max_retries: int,
    ) -> None:
        if OpenAI is None:
            raise ImportError("The `openai` package is required. Install it in the current environment first.")
        if not endpoints:
            raise ValueError(f"{name}: at least one endpoint is required")
        self.name = name
        self.model = model
        self.endpoints = list(endpoints)
        self.temperature = float(temperature)
        self.max_completion_tokens = max(1, int(max_completion_tokens))
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self._cursor = 0
        self._cursor_lock = threading.Lock()
        self._thread_local = threading.local()

    def _pick_endpoint(self) -> EndpointConfig:
        with self._cursor_lock:
            endpoint = self.endpoints[self._cursor % len(self.endpoints)]
            self._cursor += 1
        return endpoint

    def _get_client(self, endpoint: EndpointConfig) -> OpenAI:
        clients = getattr(self._thread_local, "clients", None)
        if clients is None:
            clients = {}
            self._thread_local.clients = clients
        client = clients.get(endpoint.endpoint_index)
        if client is None:
            kwargs: Dict[str, Any] = {
                "api_key": endpoint.api_key,
                "timeout": self.timeout,
            }
            if endpoint.base_url:
                kwargs["base_url"] = endpoint.base_url
            client = OpenAI(**kwargs)
            clients[endpoint.endpoint_index] = client
        return client

    def complete(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        endpoint = self._pick_endpoint()
        client = self._get_client(endpoint)
        errors: List[str] = []

        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_completion_tokens,
                )
                return {
                    "text": parse_response_text(response),
                    "model": self.model,
                    "endpoint_index": endpoint.endpoint_index,
                    "attempts": attempt,
                    "errors": errors,
                }
            except Exception as exc:
                errors.append(f"attempt_{attempt}: {exc}")
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** (attempt - 1), 8))

        raise RuntimeError(
            f"{self.name} failed after {self.max_retries} attempts on endpoint {endpoint.endpoint_index}: "
            f"{'; '.join(errors) or 'unknown error'}"
        )


def resolve_stage_value(stage_value: Optional[str], common_value: Optional[str]) -> Optional[str]:
    value = stage_value if stage_value is not None else common_value
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def resolve_stage_values(stage_values: Optional[Sequence[str]], common_values: Optional[Sequence[str]]) -> List[str]:
    values = split_csv_values(stage_values) if stage_values else []
    if values:
        return values
    return split_csv_values(common_values)


def build_endpoint_configs(
    *,
    stage_name: str,
    base_urls: Sequence[str],
    api_keys: Sequence[str],
) -> List[EndpointConfig]:
    if not api_keys:
        raise ValueError(f"{stage_name}: no API key provided")

    normalized_urls = [item.strip() for item in base_urls if str(item).strip()]
    if not normalized_urls:
        normalized_urls = [""]
    if len(normalized_urls) == 1 and len(api_keys) > 1:
        normalized_urls = normalized_urls * len(api_keys)
    if len(normalized_urls) != len(api_keys):
        raise ValueError(
            f"{stage_name}: number of base URLs ({len(normalized_urls)}) must equal the number of API keys ({len(api_keys)}), "
            "unless you pass exactly one base URL to be shared by all keys."
        )

    endpoints: List[EndpointConfig] = []
    for idx, (base_url, api_key) in enumerate(zip(normalized_urls, api_keys, strict=True)):
        endpoints.append(
            EndpointConfig(
                base_url=base_url or None,
                api_key=api_key,
                endpoint_index=idx,
            )
        )
    return endpoints


def build_stage_pool(
    args: argparse.Namespace,
    *,
    stage_name: str,
    common_model: Optional[str],
    common_base_urls: Optional[Sequence[str]],
    common_api_keys: Optional[Sequence[str]],
    stage_model: Optional[str],
    stage_base_urls: Optional[Sequence[str]],
    stage_api_keys: Optional[Sequence[str]],
    temperature: float,
    max_completion_tokens: int,
) -> OpenAIChatPool:
    model = resolve_stage_value(stage_model, common_model)
    if not model:
        raise ValueError(f"{stage_name}: no model provided")

    base_urls = resolve_stage_values(stage_base_urls, common_base_urls)
    api_keys = resolve_stage_values(stage_api_keys, common_api_keys)
    endpoints = build_endpoint_configs(
        stage_name=stage_name,
        base_urls=base_urls,
        api_keys=api_keys,
    )
    return OpenAIChatPool(
        name=stage_name,
        model=model,
        endpoints=endpoints,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )


def choose_all_pages(memory_pages: Sequence[Dict[str, Any]], max_pages: int) -> List[int]:
    page_nums: List[int] = []
    for page in memory_pages:
        page_num = int(page.get("page_num") or 0)
        if page_num > 0:
            page_nums.append(page_num)
    return page_nums[: max(1, int(max_pages))]


def sanitize_selected_pages(
    raw_pages: Any,
    available_pages: Sequence[int],
    max_pages: int,
) -> List[int]:
    available_set = set(int(page) for page in available_pages if int(page) > 0)
    selected: List[int] = []
    if isinstance(raw_pages, list):
        candidates = raw_pages
    elif isinstance(raw_pages, int):
        candidates = [raw_pages]
    elif isinstance(raw_pages, str):
        candidates = [item.strip() for item in raw_pages.strip("[]").split(",")]
    else:
        candidates = []

    for item in candidates:
        try:
            page_num = int(item)
        except Exception:
            continue
        if page_num not in available_set or page_num in selected:
            continue
        selected.append(page_num)
        if len(selected) >= max(1, int(max_pages)):
            break
    return selected


def build_default_goal(question: str) -> str:
    question = (question or "").strip()
    return f"Extract the information needed to answer this question accurately: {question}"


def plan_episode(
    *,
    record: Dict[str, Any],
    planner_pool: Optional[OpenAIChatPool],
    planner_strategy: str,
    planner_max_pages: int,
) -> Dict[str, Any]:
    memory_pages = record.get("memory_pages") or []
    available_pages = [int(page.get("page_num") or 0) for page in memory_pages if int(page.get("page_num") or 0) > 0]
    if not available_pages:
        raise ValueError("No memory pages available")

    if planner_strategy == "all_pages":
        return {
            "strategy": planner_strategy,
            "selected_pages": choose_all_pages(memory_pages, planner_max_pages),
            "goal": build_default_goal(record.get("question") or ""),
            "raw_response": None,
            "model": None,
            "endpoint_index": None,
            "attempts": 0,
            "errors": [],
            "used_fallback": False,
        }

    if planner_pool is None:
        raise ValueError("planner_strategy=llm requires a planner model")

    planner_messages = build_planner_messages(
        question=record.get("question") or "",
        memory_pages=memory_pages,
        max_pages=planner_max_pages,
    )
    planner_result = planner_pool.complete(planner_messages)
    parsed = parse_json_object_from_text(planner_result["text"])

    used_fallback = False
    goal = None
    selected_pages: List[int] = []
    if parsed is not None:
        goal = str(parsed.get("goal") or "").strip() or None
        selected_pages = sanitize_selected_pages(parsed.get("pages"), available_pages, planner_max_pages)

    if not selected_pages:
        used_fallback = True
        selected_pages = choose_all_pages(memory_pages, planner_max_pages)
    if not goal:
        used_fallback = True
        goal = build_default_goal(record.get("question") or "")

    return {
        "strategy": planner_strategy,
        "selected_pages": selected_pages,
        "goal": goal,
        "raw_response": planner_result["text"],
        "model": planner_result["model"],
        "endpoint_index": planner_result["endpoint_index"],
        "attempts": planner_result["attempts"],
        "errors": planner_result["errors"],
        "used_fallback": used_fallback,
    }


def replay_consult(
    *,
    memory_pages: Sequence[Dict[str, Any]],
    selected_pages: Sequence[int],
    goal: str,
    consult_pool: OpenAIChatPool,
) -> Dict[str, Any]:
    page_lookup = {int(page.get("page_num") or 0): page for page in memory_pages}
    running_summary = DEFAULT_PREVIOUS_SUMMARY
    consult_trace: List[Dict[str, Any]] = []

    for step_index, page_num in enumerate(selected_pages, start=1):
        page = page_lookup.get(int(page_num))
        if page is None:
            raise ValueError(f"Selected page {page_num} not found in memory_pages")
        page_raw_content = page.get("raw_content") or "[Empty page]"
        consult_messages = build_consult_messages(
            goal=goal,
            previous_summary=running_summary,
            page_content=page_raw_content,
        )
        consult_result = consult_pool.complete(consult_messages)
        parsed_summary = parse_summary(consult_result["text"])
        consult_trace.append(
            {
                "step_index": step_index,
                "page_num": int(page_num),
                "previous_summary": running_summary,
                "page_raw_content": page_raw_content,
                "page_bullets": page.get("bullets") or [],
                "raw_response": consult_result["text"],
                "summary_after_step": parsed_summary,
                "model": consult_result["model"],
                "endpoint_index": consult_result["endpoint_index"],
                "attempts": consult_result["attempts"],
                "errors": consult_result["errors"],
            }
        )
        running_summary = parsed_summary

    return {
        "consult_trace": consult_trace,
        "final_consult_summary": running_summary,
    }


def verify_episode(
    *,
    record: Dict[str, Any],
    final_consult_summary: str,
    answerer_pool: OpenAIChatPool,
) -> Dict[str, Any]:
    answerer_messages = build_answerer_messages(
        question=record.get("question") or "",
        consult_summary=final_consult_summary,
    )
    answerer_result = answerer_pool.complete(answerer_messages)
    predicted_answer = extract_final_answer_from_response(answerer_result["text"])
    matched, match_type = answers_match(record.get("answer"), predicted_answer)
    return {
        "raw_response": answerer_result["text"],
        "predicted_answer": predicted_answer,
        "matched": matched,
        "match_type": match_type,
        "model": answerer_result["model"],
        "endpoint_index": answerer_result["endpoint_index"],
        "attempts": answerer_result["attempts"],
        "errors": answerer_result["errors"],
    }


def process_record(
    record: Dict[str, Any],
    *,
    planner_pool: Optional[OpenAIChatPool],
    consult_pool: OpenAIChatPool,
    answerer_pool: OpenAIChatPool,
    planner_strategy: str,
    planner_max_pages: int,
) -> Dict[str, Any]:
    episode: Dict[str, Any] = {
        "trajectory_id": record.get("trajectory_id"),
        "dataset": record.get("dataset"),
        "question": record.get("question"),
        "gold_answer": record.get("answer"),
        "memory_page_count": int(record.get("memory_page_count") or len(record.get("memory_pages") or [])),
        "source_file": record.get("source_file"),
        "source_line": record.get("source_line"),
        "created_at": utc_now(),
        "status": "ok",
    }

    try:
        planner = plan_episode(
            record=record,
            planner_pool=planner_pool,
            planner_strategy=planner_strategy,
            planner_max_pages=planner_max_pages,
        )
        consult_result = replay_consult(
            memory_pages=record.get("memory_pages") or [],
            selected_pages=planner["selected_pages"],
            goal=planner["goal"],
            consult_pool=consult_pool,
        )
        answerer = verify_episode(
            record=record,
            final_consult_summary=consult_result["final_consult_summary"],
            answerer_pool=answerer_pool,
        )

        episode["planner"] = planner
        episode["consult_trace"] = consult_result["consult_trace"]
        episode["final_consult_summary"] = consult_result["final_consult_summary"]
        episode["answerer"] = answerer
        episode["episode_correct"] = bool(answerer["matched"])
        return episode
    except Exception as exc:
        episode["status"] = "error"
        episode["episode_correct"] = False
        episode["error"] = str(exc)
        episode.setdefault("planner", None)
        episode.setdefault("consult_trace", [])
        episode.setdefault("final_consult_summary", "")
        episode.setdefault("answerer", None)
        return episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-memory-pages", type=int, default=1)
    parser.add_argument("--planner-strategy", choices=("llm", "all_pages"), default="llm")
    parser.add_argument("--planner-max-pages", type=int, default=5)

    parser.add_argument("--model", type=str, default=None, help="Common fallback model for all stages")
    parser.add_argument("--base-url", action="append", default=None, help="Common fallback base URL")
    parser.add_argument("--api-key", action="append", default=None, help="Common fallback API key")

    parser.add_argument("--planner-model", type=str, default=None)
    parser.add_argument("--planner-base-url", action="append", default=None)
    parser.add_argument("--planner-api-key", action="append", default=None)
    parser.add_argument("--planner-temperature", type=float, default=0.0)
    parser.add_argument("--planner-max-tokens", type=int, default=512)

    parser.add_argument("--consult-model", type=str, default=None)
    parser.add_argument("--consult-base-url", action="append", default=None)
    parser.add_argument("--consult-api-key", action="append", default=None)
    parser.add_argument("--consult-temperature", type=float, default=0.0)
    parser.add_argument("--consult-max-tokens", type=int, default=2048)

    parser.add_argument("--answerer-model", type=str, default=None)
    parser.add_argument("--answerer-base-url", action="append", default=None)
    parser.add_argument("--answerer-api-key", action="append", default=None)
    parser.add_argument("--answerer-temperature", type=float, default=0.0)
    parser.add_argument("--answerer-max-tokens", type=int, default=256)

    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-retries", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_jsonl.exists():
        raise FileNotFoundError(f"Input JSONL not found: {args.input_jsonl}")

    output_root = args.output_root
    if output_root is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        output_root = DEFAULT_OUTPUT_ROOT / f"consult_teacher_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    episodes_path = output_root / "consult_teacher_episodes.jsonl"
    summary_path = output_root / "consult_teacher_summary.json"

    planner_pool: Optional[OpenAIChatPool] = None
    if args.planner_strategy == "llm":
        planner_pool = build_stage_pool(
            args,
            stage_name="planner",
            common_model=args.model,
            common_base_urls=args.base_url,
            common_api_keys=args.api_key,
            stage_model=args.planner_model,
            stage_base_urls=args.planner_base_url,
            stage_api_keys=args.planner_api_key,
            temperature=args.planner_temperature,
            max_completion_tokens=args.planner_max_tokens,
        )

    consult_pool = build_stage_pool(
        args,
        stage_name="consult",
        common_model=args.model,
        common_base_urls=args.base_url,
        common_api_keys=args.api_key,
        stage_model=args.consult_model,
        stage_base_urls=args.consult_base_url,
        stage_api_keys=args.consult_api_key,
        temperature=args.consult_temperature,
        max_completion_tokens=args.consult_max_tokens,
    )
    answerer_pool = build_stage_pool(
        args,
        stage_name="answerer",
        common_model=args.model,
        common_base_urls=args.base_url,
        common_api_keys=args.api_key,
        stage_model=args.answerer_model,
        stage_base_urls=args.answerer_base_url,
        stage_api_keys=args.answerer_api_key,
        temperature=args.answerer_temperature,
        max_completion_tokens=args.answerer_max_tokens,
    )

    processed_ids = load_processed_ids(episodes_path) if args.resume else set()
    pending_records: List[Dict[str, Any]] = []
    total_seen = 0
    skipped_for_pages = 0
    skipped_for_resume = 0

    for record in iter_jsonl(args.input_jsonl):
        total_seen += 1
        trajectory_id = str(record.get("trajectory_id") or "").strip()
        if not trajectory_id:
            trajectory_id = f"missing_id_{total_seen}"
            record["trajectory_id"] = trajectory_id
        if int(record.get("memory_page_count") or len(record.get("memory_pages") or [])) < args.min_memory_pages:
            skipped_for_pages += 1
            continue
        if trajectory_id in processed_ids:
            skipped_for_resume += 1
            continue
        pending_records.append(record)
        if args.limit > 0 and len(pending_records) >= args.limit:
            break

    counts = {
        "input_total_seen": total_seen,
        "skipped_for_pages": skipped_for_pages,
        "skipped_for_resume": skipped_for_resume,
        "resume_existing": len(processed_ids),
        "submitted": len(pending_records),
        "success_total": 0,
        "correct_total": 0,
        "error_total": 0,
    }

    mode = "a" if args.resume and episodes_path.exists() else "w"
    with episodes_path.open(mode, encoding="utf-8") as output_file:
        futures: List[Future] = []
        with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
            for record in pending_records:
                futures.append(
                    executor.submit(
                        process_record,
                        record,
                        planner_pool=planner_pool,
                        consult_pool=consult_pool,
                        answerer_pool=answerer_pool,
                        planner_strategy=args.planner_strategy,
                        planner_max_pages=args.planner_max_pages,
                    )
                )

            progress = tqdm(total=len(futures), desc="Teacher episodes") if tqdm is not None else None
            for future in as_completed(futures):
                episode = future.result()
                output_file.write(json.dumps(episode, ensure_ascii=False) + "\n")
                output_file.flush()
                os.fsync(output_file.fileno())

                if episode.get("status") == "ok":
                    counts["success_total"] += 1
                    if episode.get("episode_correct"):
                        counts["correct_total"] += 1
                else:
                    counts["error_total"] += 1

                if progress is not None:
                    progress.update(1)
            if progress is not None:
                progress.close()

    summary = {
        "created_at": utc_now(),
        "input_jsonl": str(args.input_jsonl),
        "output_root": str(output_root),
        "episodes_jsonl": str(episodes_path),
        "planner_strategy": args.planner_strategy,
        "planner_max_pages": args.planner_max_pages,
        "num_workers": args.num_workers,
        "timeout": args.timeout,
        "max_retries": args.max_retries,
        **counts,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
