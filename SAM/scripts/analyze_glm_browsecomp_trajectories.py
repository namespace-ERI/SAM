#!/usr/bin/env python3
"""Build trajectory-analysis tables for GLM BrowseComp runs."""

from __future__ import annotations

import ast
import csv
import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import mean, median
from typing import Any

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional analysis dependency
    tiktoken = None


ROOT = Path(__file__).resolve().parents[1] / "data" / "BrowseComp"
RESULTS = ROOT / "results"
JUDGE_SUFFIX = "__gpt-4.1-2025-04-14"

RUNS = [
    {
        "key": "naive",
        "label": "naive",
        "stem": "eval_results_glm-4.7_bc_single_context128k_naive_eval200_final",
    },
    {
        "key": "discard",
        "label": "budget64k_discard",
        "stem": "eval_results_glm-4.7_bc_single_context128k_budget64k_discard_eval200_final",
    },
    {
        "key": "recent5",
        "label": "budget64k_recent5",
        "stem": "eval_results_glm-4.7_bc_single_context128k_budget64k_recent5_eval200_final",
    },
    {
        "key": "sum",
        "label": "budget64k_sum",
        "stem": "eval_results_glm-4.7_bc_single_context128k_budget64k_sum_eval200_final",
    },
    {
        "key": "mem_v2",
        "label": "budget64k_mem_v2",
        "stem": "eval_results_glm-4.7_bc_single_context128k_budget64k_mem_v2_eval200_final",
    },
]

PRIMARY_KEY = "mem_v2"

if tiktoken is not None:
    TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
    TOKEN_COUNTER_NAME = "cl100k_base"
else:
    TOKEN_ENCODER = None
    TOKEN_COUNTER_NAME = "fallback_cjk_chars_plus_non_cjk_chars_div4"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def maybe_num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return float(value)
    return None


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.{digits}f}"


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def corr_binary(rows: list[dict[str, Any]], metric: str) -> float | None:
    pairs = [
        (1.0 if r["correct"] else 0.0, maybe_num(r.get(metric)))
        for r in rows
        if maybe_num(r.get(metric)) is not None
    ]
    pairs = [(y, x) for y, x in pairs if x is not None]
    if len(pairs) < 2:
        return None
    ys = [p[0] for p in pairs]
    xs = [p[1] for p in pairs]
    mx = mean(xs)
    my = mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    return sum((x - mx) * (y - my) for y, x in pairs) / math.sqrt(vx * vy)


def table(headers: list[str], rows: list[list[Any]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def md_anchor(path: Path) -> str:
    return f"`{path}`"


def parse_tool_calls(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            return []
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    return []


def tool_name(call: dict[str, Any]) -> str | None:
    fn = call.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    if isinstance(call.get("name"), str):
        return call["name"]
    return None


def fallback_tool_usage(messages: list[dict[str, Any]]) -> dict[str, int]:
    usage: Counter[str] = Counter()
    for msg in messages:
        for call in parse_tool_calls(msg.get("tool_calls")):
            name = tool_name(call)
            if name:
                usage[name] += 1
    if usage:
        return dict(usage)
    tool_msgs = sum(1 for msg in messages if msg.get("role") == "tool")
    return {"tool": tool_msgs} if tool_msgs else {}


def tool_result_tokens_by_name(messages: list[dict[str, Any]]) -> dict[str, int]:
    call_names: dict[str, str] = {}
    for msg in messages:
        for call in parse_tool_calls(msg.get("tool_calls")):
            name = tool_name(call)
            call_id = call.get("id") or call.get("tool_call_id")
            if name and call_id:
                call_names[str(call_id)] = name

    usage: Counter[str] = Counter()
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        name = msg.get("name")
        if not isinstance(name, str) or not name:
            tool_call_id = msg.get("tool_call_id")
            name = call_names.get(str(tool_call_id)) if tool_call_id else None
        if not name:
            name = "tool"
        usage[name] += count_text_tokens_est(stringify_message_for_tokens(msg))
    return dict(usage)


def role_count(messages: list[dict[str, Any]], role: str) -> int:
    return sum(1 for msg in messages if msg.get("role") == role)


def count_tool_rounds(messages: list[dict[str, Any]]) -> int:
    return sum(1 for msg in messages if parse_tool_calls(msg.get("tool_calls")))


def content_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        for key in ("content", "reasoning_content"):
            val = msg.get(key)
            if isinstance(val, str):
                total += len(val)
    return total


def count_text_tokens_est(text: str) -> int:
    """Approximate tokens for analysis when API usage is not logged."""
    text = str(text or "")
    if not text:
        return 0
    if TOKEN_ENCODER is not None:
        return len(TOKEN_ENCODER.encode(text))

    cjk_chars = len(re.findall(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]", text))
    non_cjk = re.sub(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]", "", text)
    # A conservative no-tokenizer fallback: CJK chars are roughly one token,
    # and Latin-heavy text averages around four characters per token.
    return int(cjk_chars + math.ceil(len(non_cjk) / 4))


def stringify_tool_calls(tool_calls: Any) -> str:
    calls = parse_tool_calls(tool_calls)
    if not calls:
        return ""
    return json.dumps(calls, ensure_ascii=False)


def stringify_message_for_tokens(message: dict[str, Any]) -> str:
    parts: list[str] = []
    role = str(message.get("role") or "").strip()
    if role:
        parts.append(role)
    for key in ("content", "reasoning_content"):
        val = message.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
        elif val:
            parts.append(json.dumps(val, ensure_ascii=False))
    tool_calls = stringify_tool_calls(message.get("tool_calls"))
    if tool_calls:
        parts.append(tool_calls)
    if message.get("role") == "tool":
        for key in ("name", "tool_call_id"):
            val = message.get(key)
            if val:
                parts.append(str(val))
    return "\n\n".join(parts)


def count_messages_tokens_est(messages: list[dict[str, Any]]) -> int:
    return sum(count_text_tokens_est(stringify_message_for_tokens(msg)) for msg in messages)


def count_role_tokens_est(messages: list[dict[str, Any]], role: str) -> int:
    return sum(
        count_text_tokens_est(stringify_message_for_tokens(msg))
        for msg in messages
        if msg.get("role") == role
    )


def messages_text(messages: list[dict[str, Any]]) -> str:
    return json.dumps(messages, ensure_ascii=False)


def split_shared_memory_pages(shared_memory: str) -> list[dict[str, Any]]:
    if not isinstance(shared_memory, str) or not shared_memory.strip():
        return []
    pattern = re.compile(r"(?m)^Page\s+(\d+):\s*$")
    matches = list(pattern.finditer(shared_memory))
    pages: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(shared_memory)
        text = shared_memory[start:end].strip()
        body = shared_memory[match.end():end].strip()
        pages.append(
            {
                "page_num": page_num,
                "text": text,
                "body": body,
                "chars": len(text),
                "tokens_est": count_text_tokens_est(text),
            }
        )
    return pages


def detect_ctx_management_trigger(
    method: str,
    result_messages: list[dict[str, Any]],
    full_messages: list[dict[str, Any]],
    memory_page_count: float | None,
) -> tuple[bool | None, str]:
    """Infer whether a context-management strategy actually changed live context.

    The runners do not persist a single common "triggered" flag, so this mirrors
    each strategy's observable result-state marker.
    """
    if method == "naive":
        return None, "naive_no_ctx_management"

    result_text = messages_text(result_messages)

    if method == "discard":
        if not result_messages:
            return None, "missing_result_messages"
        triggered = "[tool_response_truncated]" in result_text
        return triggered, "result_messages_contain_tool_response_truncated"

    if method in {"recent5", "sum"}:
        if not result_messages or not full_messages:
            return None, "missing_result_or_full_messages"
        triggered = len(result_messages) < len(full_messages)
        return triggered, "result_messages_shorter_than_full_trajectory"

    if method == "mem_v2":
        triggered = (memory_page_count or 0) > 0 or "Context Window Notice" in result_text
        return triggered, "memory_page_count_gt_0_or_context_window_notice"

    return None, "unknown_method"


def load_trajectory(row: dict[str, Any], log_dir: Path) -> tuple[dict[str, Any] | None, Path | None]:
    paths: list[Path] = []
    raw_path = row.get("aggagent_trajectory_path")
    if raw_path:
        paths.append(Path(raw_path))
    item_id = row["id"]
    paths.extend(
        [
            log_dir / "aggagent" / f"{item_id}.json",
            log_dir / f"{item_id}.json",
        ]
    )
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        if not path.exists():
            continue
        try:
            obj = load_json(path)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj, path
        if isinstance(obj, list):
            return {"messages": obj, "trajectory": obj, "debug_data": {}, "metadata": {}}, path
    return None, None


def collect_rows() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}

    for run in RUNS:
        stem = run["stem"]
        raw_path = RESULTS / f"{stem}.jsonl"
        scored_path = RESULTS / f"{stem}{JUDGE_SUFFIX}_scored.jsonl"
        summary_path = RESULTS / f"{stem}{JUDGE_SUFFIX}_summary.json"
        meta_path = RESULTS / f"{stem}.jsonl.run_meta.json"

        raw_rows = read_jsonl(raw_path)
        scored_by_id = {str(r["id"]): r for r in read_jsonl(scored_path)}
        summary = load_json(summary_path)
        meta = load_json(meta_path)
        log_dir = Path(meta["log_dir"])

        summaries[run["key"]] = {
            "run": run,
            "raw_path": raw_path,
            "scored_path": scored_path,
            "summary_path": summary_path,
            "meta_path": meta_path,
            "log_dir": log_dir,
            "summary": summary,
            "meta": meta,
        }

        for row in raw_rows:
            item_id = str(row["id"])
            scored = scored_by_id[item_id]
            traj_obj, traj_path = load_trajectory(row, log_dir)
            messages: list[dict[str, Any]] = []
            result_messages = [
                m for m in (row.get("messages", []) or []) if isinstance(m, dict)
            ]
            metadata: dict[str, Any] = {}
            debug_data: dict[str, Any] = {}
            if traj_obj:
                raw_messages = (
                    traj_obj.get("trajectory")
                    or traj_obj.get("messages")
                    or traj_obj.get("debug_data", {}).get("full_messages")
                    or []
                )
                if isinstance(raw_messages, list):
                    messages = [m for m in raw_messages if isinstance(m, dict)]
                metadata = traj_obj.get("metadata") or {}
                debug_data = traj_obj.get("debug_data") or {}

            result_rounds = maybe_num(row.get("total_rounds"))
            metadata_rounds = maybe_num(metadata.get("total_rounds"))
            derived_rounds = role_count(messages, "assistant") if messages else None
            total_rounds = result_rounds or metadata_rounds or (
                float(derived_rounds) if derived_rounds else None
            )

            result_tool_rounds = maybe_num(row.get("tool_call_rounds"))
            metadata_tool_rounds = maybe_num(metadata.get("tool_call_rounds"))
            derived_tool_rounds = count_tool_rounds(messages) if messages else None
            tool_call_rounds = result_tool_rounds or metadata_tool_rounds or (
                float(derived_tool_rounds) if derived_tool_rounds is not None else None
            )

            tool_usage = debug_data.get("tool_usage")
            if not isinstance(tool_usage, dict):
                tool_usage = fallback_tool_usage(messages)
            clean_usage = {
                str(k): int(v)
                for k, v in tool_usage.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            tool_result_tokens = tool_result_tokens_by_name(messages) if messages else {}
            tool_usage_known = bool(traj_obj) or bool(messages)
            actual_tool_calls = sum(clean_usage.values()) if tool_usage_known else None
            search_calls = clean_usage.get("search", 0) if tool_usage_known else None
            visit_calls = clean_usage.get("visit", 0) if tool_usage_known else None
            memory_calls = clean_usage.get("memory", 0) if tool_usage_known else None
            other_tool_calls = (
                sum(v for k, v in clean_usage.items() if k not in {"search", "visit", "memory"})
                if tool_usage_known
                else None
            )

            memory_page_count = maybe_num(row.get("memory_page_count"))
            if memory_page_count is None:
                memory_page_count = maybe_num(metadata.get("memory_page_count"))

            process_time = maybe_num(row.get("total_process_time"))
            if process_time is None:
                process_time = maybe_num(metadata.get("total_process_time"))

            shared_memory = metadata.get("shared_memory")
            if shared_memory is None:
                shared_memory = row.get("shared_memory", "")
            if not isinstance(shared_memory, str):
                shared_memory = ""
            shared_memory_pages = split_shared_memory_pages(shared_memory)
            memory_page_tokens_list = [page["tokens_est"] for page in shared_memory_pages]
            memory_page_chars_list = [page["chars"] for page in shared_memory_pages]
            shared_memory_tokens_est = count_text_tokens_est(shared_memory)
            mean_memory_page_tokens_est = (
                mean(memory_page_tokens_list) if memory_page_tokens_list
                else None
            )
            max_memory_page_tokens_est = (
                max(memory_page_tokens_list) if memory_page_tokens_list
                else None
            )

            result_context_tokens_est = count_messages_tokens_est(result_messages)
            full_trajectory_tokens_est = count_messages_tokens_est(messages) if messages else None
            assistant_tokens_est = count_role_tokens_est(messages, "assistant") if messages else None
            tool_result_tokens_est = count_role_tokens_est(messages, "tool") if messages else None
            search_result_tokens_est = tool_result_tokens.get("search", 0) if messages else None
            visit_result_tokens_est = tool_result_tokens.get("visit", 0) if messages else None
            memory_result_tokens_est = tool_result_tokens.get("memory", 0) if messages else None
            ctx_saved_tokens_est = (
                full_trajectory_tokens_est - result_context_tokens_est
                if full_trajectory_tokens_est is not None
                else None
            )
            context_compression_ratio = (
                result_context_tokens_est / full_trajectory_tokens_est
                if full_trajectory_tokens_est
                else None
            )

            ctx_triggered, ctx_rule = detect_ctx_management_trigger(
                run["key"],
                result_messages,
                messages,
                memory_page_count,
            )

            out = {
                "method": run["key"],
                "method_label": run["label"],
                "id": item_id,
                "question": row.get("question"),
                "answer": row.get("answer"),
                "correct": bool(scored.get("correct")),
                "judgement": scored.get("judgement"),
                "judge_mode": scored.get("judge_mode"),
                "confidence": maybe_num(scored.get("confidence")),
                "termination": row.get("termination"),
                "has_prediction": bool(row.get("prediction")),
                "prediction_is_no_answer": str(row.get("prediction") or "").strip().lower()
                == "no answer found.",
                "result_rounds": result_rounds,
                "total_rounds": total_rounds,
                "total_rounds_source": "result"
                if result_rounds is not None
                else ("metadata" if metadata_rounds is not None else ("derived" if total_rounds is not None else "")),
                "tool_call_rounds": tool_call_rounds,
                "tool_call_rounds_source": "result"
                if result_tool_rounds is not None
                else (
                    "metadata"
                    if metadata_tool_rounds is not None
                    else ("derived" if tool_call_rounds is not None else "")
                ),
                "actual_tool_calls": actual_tool_calls,
                "search_calls": search_calls,
                "visit_calls": visit_calls,
                "memory_calls": memory_calls,
                "other_tool_calls": other_tool_calls,
                "tool_result_messages": role_count(messages, "tool"),
                "message_count": len(messages) if messages else len(row.get("messages", []) or []),
                "assistant_messages": role_count(messages, "assistant"),
                "trajectory_chars": content_chars(messages)
                if messages
                else content_chars(row.get("messages", []) or []),
                "memory_page_count": memory_page_count,
                "shared_memory_chars": len(shared_memory),
                "shared_memory_tokens_est": shared_memory_tokens_est,
                "shared_memory_page_count_observed": len(shared_memory_pages),
                "memory_page_tokens_est_list": ";".join(str(x) for x in memory_page_tokens_list),
                "memory_page_chars_list": ";".join(str(x) for x in memory_page_chars_list),
                "mean_memory_page_tokens_est": mean_memory_page_tokens_est,
                "max_memory_page_tokens_est": max_memory_page_tokens_est,
                "result_context_tokens_est": result_context_tokens_est,
                "full_trajectory_tokens_est": full_trajectory_tokens_est,
                "assistant_tokens_est": assistant_tokens_est,
                "tool_result_tokens_est": tool_result_tokens_est,
                "search_result_tokens_est": search_result_tokens_est,
                "visit_result_tokens_est": visit_result_tokens_est,
                "memory_result_tokens_est": memory_result_tokens_est,
                "ctx_saved_tokens_est": ctx_saved_tokens_est,
                "context_compression_ratio": context_compression_ratio,
                "ctx_management_triggered": ctx_triggered,
                "ctx_management_trigger_rule": ctx_rule,
                "total_process_time": process_time,
                "trajectory_path": str(traj_path) if traj_path else "",
                "raw_path": str(raw_path),
                "log_dir": str(log_dir),
            }
            all_rows.append(out)

    return all_rows, summaries


def bucket_value(value: Any, buckets: list[tuple[float | None, float | None, str]]) -> str:
    num = maybe_num(value)
    if num is None:
        return "missing"
    for lo, hi, label in buckets:
        if (lo is None or num >= lo) and (hi is None or num <= hi):
            return label
    return "missing"


ROUND_BUCKETS = [
    (None, 10, "<=10"),
    (11, 20, "11-20"),
    (21, 40, "21-40"),
    (41, 80, "41-80"),
    (81, None, ">80"),
]

TOOL_BUCKETS = [
    (None, 10, "<=10"),
    (11, 25, "11-25"),
    (26, 50, "26-50"),
    (51, 100, "51-100"),
    (101, None, ">100"),
]

SEARCH_BUCKETS = [
    (None, 10, "<=10"),
    (11, 25, "11-25"),
    (26, 50, "26-50"),
    (51, 100, "51-100"),
    (101, None, ">100"),
]

VISIT_BUCKETS = [
    (None, 3, "<=3"),
    (4, 8, "4-8"),
    (9, 15, "9-15"),
    (16, 30, "16-30"),
    (31, None, ">30"),
]

CONFIDENCE_BUCKETS = [
    (None, 49, "<50"),
    (50, 69, "50-69"),
    (70, 89, "70-89"),
    (90, 100, "90-100"),
]

MEMORY_PAGE_BUCKETS = [
    (0, 0, "0"),
    (1, 1, "1"),
    (2, 3, "2-3"),
    (4, None, ">=4"),
]

MEMORY_CALL_BUCKETS = [
    (0, 0, "0"),
    (1, 1, "1"),
    (2, 3, "2-3"),
    (4, None, ">=4"),
]

MEMORY_PAGE_TOKEN_BUCKETS = [
    (0, 1000, "<=1k"),
    (1001, 3000, "1k-3k"),
    (3001, 6000, "3k-6k"),
    (6001, 10000, "6k-10k"),
    (10001, None, ">10k"),
]


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    answered = sum(1 for r in rows if r["has_prediction"])
    final_answer = sum(1 for r in rows if r.get("termination") == "answer (final assistant response)")
    no_answer = sum(1 for r in rows if r["prediction_is_no_answer"] or r.get("termination") == "no answer found")
    missing_pred = n - answered

    def vals(key: str) -> list[float]:
        return [v for r in rows if (v := maybe_num(r.get(key))) is not None]

    return {
        "n": n,
        "correct": correct,
        "accuracy": 100 * correct / n if n else None,
        "answered": answered,
        "completed_accuracy": 100 * correct / answered if answered else None,
        "final_answer": final_answer,
        "no_answer": no_answer,
        "missing_prediction": missing_pred,
        "rounds_n": len(vals("total_rounds")),
        "mean_rounds": mean(vals("total_rounds")) if vals("total_rounds") else None,
        "median_rounds": median(vals("total_rounds")) if vals("total_rounds") else None,
        "p90_rounds": quantile(vals("total_rounds"), 0.9),
        "max_rounds": max(vals("total_rounds")) if vals("total_rounds") else None,
        "mean_tool_rounds": mean(vals("tool_call_rounds")) if vals("tool_call_rounds") else None,
        "mean_actual_tools": mean(vals("actual_tool_calls")) if vals("actual_tool_calls") else None,
        "mean_search": mean(vals("search_calls")) if vals("search_calls") else None,
        "mean_visit": mean(vals("visit_calls")) if vals("visit_calls") else None,
        "mean_memory_calls": mean(vals("memory_calls")) if vals("memory_calls") else None,
        "mean_time": mean(vals("total_process_time")) if vals("total_process_time") else None,
        "median_time": median(vals("total_process_time")) if vals("total_process_time") else None,
        "p90_time": quantile(vals("total_process_time"), 0.9),
        "mean_confidence": mean(vals("confidence")) if vals("confidence") else None,
        "mean_shared_memory_tokens_est": mean(vals("shared_memory_tokens_est")) if vals("shared_memory_tokens_est") else None,
        "median_shared_memory_tokens_est": median(vals("shared_memory_tokens_est")) if vals("shared_memory_tokens_est") else None,
        "p90_shared_memory_tokens_est": quantile(vals("shared_memory_tokens_est"), 0.9),
        "mean_memory_page_tokens_est": mean(vals("mean_memory_page_tokens_est")) if vals("mean_memory_page_tokens_est") else None,
        "mean_max_memory_page_tokens_est": mean(vals("max_memory_page_tokens_est")) if vals("max_memory_page_tokens_est") else None,
        "mean_memory_result_tokens_est": mean(vals("memory_result_tokens_est")) if vals("memory_result_tokens_est") else None,
        "mean_full_trajectory_tokens_est": mean(vals("full_trajectory_tokens_est")) if vals("full_trajectory_tokens_est") else None,
        "median_full_trajectory_tokens_est": median(vals("full_trajectory_tokens_est")) if vals("full_trajectory_tokens_est") else None,
        "p90_full_trajectory_tokens_est": quantile(vals("full_trajectory_tokens_est"), 0.9),
        "mean_result_context_tokens_est": mean(vals("result_context_tokens_est")) if vals("result_context_tokens_est") else None,
        "mean_ctx_saved_tokens_est": mean(vals("ctx_saved_tokens_est")) if vals("ctx_saved_tokens_est") else None,
        "mean_context_compression_ratio": mean(vals("context_compression_ratio")) if vals("context_compression_ratio") else None,
    }


def bucket_table(
    rows: list[dict[str, Any]],
    method_order: list[str],
    metric: str,
    buckets: list[tuple[float | None, float | None, str]],
) -> list[list[str]]:
    labels = [b[2] for b in buckets] + ["missing"]
    out: list[list[str]] = []
    for method in method_order:
        mrows = [r for r in rows if r["method"] == method]
        for label in labels:
            group = [r for r in mrows if bucket_value(r.get(metric), buckets) == label]
            if not group:
                continue
            summ = summarize_group(group)
            out.append(
                [
                    next(run["label"] for run in RUNS if run["key"] == method),
                    label,
                    summ["n"],
                    summ["correct"],
                    pct(summ["accuracy"]),
                    fmt_num(summ["mean_rounds"], 1),
                    fmt_num(summ["mean_actual_tools"], 1),
                    fmt_num(summ["mean_memory_calls"], 2),
                    fmt_num(summ["mean_time"], 1),
                ]
            )
    return out


def quartile_groups(
    rows: list[dict[str, Any]], metric: str
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    valid = [r for r in rows if maybe_num(r.get(metric)) is not None]
    valid = sorted(valid, key=lambda r: maybe_num(r.get(metric)) or 0)
    if not valid:
        return []
    groups = []
    n = len(valid)
    for i in range(4):
        lo = round(i * n / 4)
        hi = round((i + 1) * n / 4)
        groups.append(valid[lo:hi])
    out: list[tuple[str, str, list[dict[str, Any]]]] = []
    for i, group in enumerate(groups, 1):
        values = [maybe_num(r.get(metric)) for r in group]
        values = [v for v in values if v is not None]
        out.append((f"Q{i}", f"{fmt_num(min(values), 1)}-{fmt_num(max(values), 1)}", group))
    return out


def quartile_bucket_rows(rows: list[dict[str, Any]], metric: str) -> list[list[str]]:
    out: list[list[str]] = []
    for label, value_range, group in quartile_groups(rows, metric):
        summ = summarize_group(group)
        out.append(
            [
                label,
                value_range,
                summ["n"],
                summ["correct"],
                pct(summ["accuracy"]),
                fmt_num(summ["mean_rounds"], 1),
                fmt_num(summ["mean_actual_tools"], 1),
                fmt_num(summ["mean_memory_calls"], 2),
                fmt_num(summ["mean_confidence"], 1),
            ]
        )
    return out


def quartile_bucket_rows_by_method(
    rows: list[dict[str, Any]], method_order: list[str], metric: str
) -> list[list[str]]:
    out: list[list[str]] = []
    for method in method_order:
        label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        for quartile, value_range, group in quartile_groups(mrows, metric):
            summ = summarize_group(group)
            out.append(
                [
                    label,
                    quartile,
                    value_range,
                    summ["n"],
                    summ["correct"],
                    pct(summ["accuracy"]),
                    fmt_num(summ["mean_rounds"], 1),
                    fmt_num(summ["mean_actual_tools"], 1),
                    fmt_num(summ["mean_memory_calls"], 2),
                    fmt_num(summ["mean_confidence"], 1),
                ]
            )
    return out


def quartile_drop_rows(
    rows: list[dict[str, Any]], method_order: list[str], metric: str
) -> list[list[str]]:
    out: list[list[str]] = []
    for method in method_order:
        label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        groups = quartile_groups(mrows, metric)
        if len(groups) != 4:
            continue
        q1_label, q1_range, q1_group = groups[0]
        q4_label, q4_range, q4_group = groups[-1]
        q1 = summarize_group(q1_group)
        q4 = summarize_group(q4_group)
        q1_acc = q1["accuracy"]
        q4_acc = q4["accuracy"]
        drop = q4_acc - q1_acc if q1_acc is not None and q4_acc is not None else None
        out.append(
            [
                label,
                f"{q1_label} ({q1_range})",
                pct(q1_acc),
                f"{q4_label} ({q4_range})",
                pct(q4_acc),
                fmt_num(drop, 1),
            ]
        )
    return out


def correct_vs_wrong_rows(rows: list[dict[str, Any]]) -> list[list[str]]:
    out: list[list[str]] = []
    for label, group in [("正确", [r for r in rows if r["correct"]]), ("错误/未回答", [r for r in rows if not r["correct"]])]:
        summ = summarize_group(group)
        out.append(
            [
                label,
                summ["n"],
                fmt_num(summ["mean_rounds"], 2),
                fmt_num(summ["median_rounds"], 2),
                fmt_num(summ["mean_actual_tools"], 2),
                fmt_num(summ["mean_search"], 2),
                fmt_num(summ["mean_visit"], 2),
                fmt_num(summ["mean_memory_calls"], 2),
                fmt_num(summ["mean_time"], 2),
                fmt_num(summ["mean_confidence"], 2),
            ]
        )
    return out


def correct_vs_wrong_rows_by_method(
    rows: list[dict[str, Any]], method_order: list[str]
) -> list[list[str]]:
    out: list[list[str]] = []
    for method in method_order:
        method_label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        for group_label, group in [
            ("正确", [r for r in mrows if r["correct"]]),
            ("错误/未回答", [r for r in mrows if not r["correct"]]),
        ]:
            summ = summarize_group(group)
            out.append(
                [
                    method_label,
                    group_label,
                    summ["n"],
                    fmt_num(summ["mean_rounds"], 2),
                    fmt_num(summ["median_rounds"], 2),
                    fmt_num(summ["mean_actual_tools"], 2),
                    fmt_num(summ["mean_search"], 2),
                    fmt_num(summ["mean_visit"], 2),
                    fmt_num(summ["mean_memory_calls"], 2),
                    fmt_num(summ["mean_time"], 2),
                    fmt_num(summ["mean_confidence"], 2),
                ]
            )
    return out


def correlation_rows_by_method(rows: list[dict[str, Any]], method_order: list[str]) -> list[list[str]]:
    metrics = [
        ("total_rounds", "rounds"),
        ("actual_tool_calls", "tools"),
        ("search_calls", "search"),
        ("visit_calls", "visit"),
        ("total_process_time", "time"),
        ("message_count", "messages"),
        ("trajectory_chars", "chars"),
    ]
    out: list[list[str]] = []
    for method in method_order:
        method_label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        out.append([method_label] + [fmt_num(corr_binary(mrows, metric), 3) for metric, _ in metrics])
    return out


def ctx_management_rows(rows: list[dict[str, Any]], method_order: list[str]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for method in method_order:
        if method == "naive":
            continue
        method_label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        triggered = [r for r in mrows if r.get("ctx_management_triggered") is True]
        not_triggered = [r for r in mrows if r.get("ctx_management_triggered") is False]
        unknown = [r for r in mrows if r.get("ctx_management_triggered") is None]
        trig = summarize_group(triggered)
        no_trig = summarize_group(not_triggered)
        trig_acc = trig["accuracy"]
        no_acc = no_trig["accuracy"]
        delta = trig_acc - no_acc if trig_acc is not None and no_acc is not None else None
        rule = next((r.get("ctx_management_trigger_rule") for r in mrows if r.get("ctx_management_trigger_rule")), "")
        out.append(
            [
                method_label,
                rule,
                trig["n"],
                trig["correct"],
                pct(trig_acc),
                fmt_num(trig["mean_rounds"], 1),
                fmt_num(trig["mean_actual_tools"], 1),
                fmt_num(trig["mean_memory_calls"], 2),
                fmt_num(trig["mean_confidence"], 1),
                not_triggered and no_trig["n"] or 0,
                no_trig["correct"],
                pct(no_acc),
                fmt_num(no_trig["mean_rounds"], 1),
                fmt_num(no_trig["mean_actual_tools"], 1),
                fmt_num(no_trig["mean_memory_calls"], 2),
                fmt_num(no_trig["mean_confidence"], 1),
                len(unknown),
                fmt_num(delta, 1),
            ]
        )
    return out


def confidence_bucket_rows(rows: list[dict[str, Any]], method_order: list[str]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for method in method_order:
        method_label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        for label in [b[2] for b in CONFIDENCE_BUCKETS] + ["missing"]:
            group = [r for r in mrows if bucket_value(r.get("confidence"), CONFIDENCE_BUCKETS) == label]
            if not group:
                continue
            summ = summarize_group(group)
            out.append(
                [
                    method_label,
                    label,
                    summ["n"],
                    summ["correct"],
                    pct(summ["accuracy"]),
                    fmt_num(summ["mean_confidence"], 1),
                    fmt_num(summ["mean_rounds"], 1),
                    fmt_num(summ["mean_actual_tools"], 1),
                ]
            )
    return out


def confidence_quartile_rows(rows: list[dict[str, Any]], method_order: list[str]) -> list[list[Any]]:
    return quartile_bucket_rows_by_method(rows, method_order, "confidence")


def confidence_correct_wrong_summary(rows: list[dict[str, Any]], method_order: list[str]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for method in method_order:
        method_label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        correct = summarize_group([r for r in mrows if r["correct"]])
        wrong = summarize_group([r for r in mrows if not r["correct"]])
        out.append(
            [
                method_label,
                correct["n"],
                fmt_num(correct["mean_confidence"], 1),
                wrong["n"],
                fmt_num(wrong["mean_confidence"], 1),
                fmt_num((correct["mean_confidence"] or 0) - (wrong["mean_confidence"] or 0), 1)
                if correct["mean_confidence"] is not None and wrong["mean_confidence"] is not None
                else "-",
            ]
        )
    return out


def ctx_management_confidence_bucket_rows(
    rows: list[dict[str, Any]], method_order: list[str]
) -> list[list[Any]]:
    out: list[list[Any]] = []
    for method in method_order:
        if method == "naive":
            continue
        method_label = next(run["label"] for run in RUNS if run["key"] == method)
        mrows = [r for r in rows if r["method"] == method]
        for trigger_value, trigger_label in [(True, "触发"), (False, "未触发")]:
            subset = [r for r in mrows if r.get("ctx_management_triggered") is trigger_value]
            if not subset:
                continue
            for bucket in [b[2] for b in CONFIDENCE_BUCKETS] + ["missing"]:
                group = [
                    r
                    for r in subset
                    if bucket_value(r.get("confidence"), CONFIDENCE_BUCKETS) == bucket
                ]
                if not group:
                    continue
                summ = summarize_group(group)
                out.append(
                    [
                        method_label,
                        trigger_label,
                        bucket,
                        summ["n"],
                        summ["correct"],
                        pct(summ["accuracy"]),
                        fmt_num(summ["mean_confidence"], 1),
                        fmt_num(summ["mean_rounds"], 1),
                    ]
                )
    return out


def memory_call_summary_rows(rows: list[dict[str, Any]]) -> list[list[Any]]:
    primary_rows = [r for r in rows if r["method"] == PRIMARY_KEY]
    out: list[list[Any]] = []
    groups = [
        ("未调用 memory tool", [r for r in primary_rows if (maybe_num(r.get("memory_calls")) or 0) == 0]),
        ("调用过 memory tool", [r for r in primary_rows if (maybe_num(r.get("memory_calls")) or 0) > 0]),
    ]
    for label, group in groups:
        if not group:
            continue
        summ = summarize_group(group)
        out.append(
            [
                label,
                summ["n"],
                summ["correct"],
                pct(summ["accuracy"]),
                fmt_num(summ["mean_rounds"], 1),
                fmt_num(summ["mean_actual_tools"], 1),
                fmt_num(summ["mean_memory_calls"], 2),
                fmt_num(summ["mean_shared_memory_tokens_est"], 1),
                fmt_num(summ["mean_memory_result_tokens_est"], 1),
                fmt_num(summ["mean_confidence"], 1),
            ]
        )
    return out


def memory_call_bucket_rows(rows: list[dict[str, Any]]) -> list[list[Any]]:
    primary_rows = [r for r in rows if r["method"] == PRIMARY_KEY]
    out: list[list[Any]] = []
    for label in [b[2] for b in MEMORY_CALL_BUCKETS] + ["missing"]:
        group = [r for r in primary_rows if bucket_value(r.get("memory_calls"), MEMORY_CALL_BUCKETS) == label]
        if not group:
            continue
        summ = summarize_group(group)
        out.append(
            [
                label,
                summ["n"],
                summ["correct"],
                pct(summ["accuracy"]),
                fmt_num(summ["mean_rounds"], 1),
                fmt_num(summ["mean_actual_tools"], 1),
                fmt_num(summ["mean_shared_memory_tokens_est"], 1),
                fmt_num(summ["mean_memory_result_tokens_est"], 1),
                fmt_num(summ["mean_confidence"], 1),
            ]
        )
    return out


def memory_page_call_cross_rows(rows: list[dict[str, Any]]) -> list[list[Any]]:
    primary_rows = [r for r in rows if r["method"] == PRIMARY_KEY]
    out: list[list[Any]] = []
    groups = [
        (
            "无 page / 未调用",
            [
                r
                for r in primary_rows
                if (maybe_num(r.get("memory_page_count")) or 0) == 0
                and (maybe_num(r.get("memory_calls")) or 0) == 0
            ],
        ),
        (
            "无 page / 调用过",
            [
                r
                for r in primary_rows
                if (maybe_num(r.get("memory_page_count")) or 0) == 0
                and (maybe_num(r.get("memory_calls")) or 0) > 0
            ],
        ),
        (
            "有 page / 未调用",
            [
                r
                for r in primary_rows
                if (maybe_num(r.get("memory_page_count")) or 0) > 0
                and (maybe_num(r.get("memory_calls")) or 0) == 0
            ],
        ),
        (
            "有 page / 调用过",
            [
                r
                for r in primary_rows
                if (maybe_num(r.get("memory_page_count")) or 0) > 0
                and (maybe_num(r.get("memory_calls")) or 0) > 0
            ],
        ),
    ]
    for label, group in groups:
        if not group:
            continue
        summ = summarize_group(group)
        out.append(
            [
                label,
                summ["n"],
                summ["correct"],
                pct(summ["accuracy"]),
                fmt_num(summ["mean_rounds"], 1),
                fmt_num(summ["mean_actual_tools"], 1),
                fmt_num(summ["mean_memory_calls"], 2),
                fmt_num(summ["mean_shared_memory_tokens_est"], 1),
                fmt_num(summ["mean_memory_result_tokens_est"], 1),
                fmt_num(summ["mean_confidence"], 1),
            ]
        )
    return out


def memory_page_token_bucket_rows(page_rows: list[dict[str, Any]]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for label in [b[2] for b in MEMORY_PAGE_TOKEN_BUCKETS] + ["missing"]:
        group = [
            r
            for r in page_rows
            if bucket_value(r.get("page_tokens_est"), MEMORY_PAGE_TOKEN_BUCKETS) == label
        ]
        if not group:
            continue
        n = len(group)
        correct = sum(1 for r in group if r["correct"])
        out.append(
            [
                label,
                n,
                len({r["id"] for r in group}),
                correct,
                pct(100 * correct / n if n else None),
                fmt_num(mean([r["page_tokens_est"] for r in group]), 1),
                fmt_num(mean([r["page_chars"] for r in group]), 1),
                fmt_num(mean([r["sample_memory_page_count"] for r in group]), 1),
            ]
        )
    return out


def memory_page_count_token_rows(rows: list[dict[str, Any]]) -> list[list[Any]]:
    primary_rows = [r for r in rows if r["method"] == PRIMARY_KEY]
    out: list[list[Any]] = []
    for label in [b[2] for b in MEMORY_PAGE_BUCKETS] + ["missing"]:
        group = [r for r in primary_rows if bucket_value(r.get("memory_page_count"), MEMORY_PAGE_BUCKETS) == label]
        if not group:
            continue
        summ = summarize_group(group)
        out.append(
            [
                label,
                summ["n"],
                summ["correct"],
                pct(summ["accuracy"]),
                fmt_num(summ["mean_shared_memory_tokens_est"], 1),
                fmt_num(summ["median_shared_memory_tokens_est"], 1),
                fmt_num(summ["p90_shared_memory_tokens_est"], 1),
                fmt_num(summ["mean_memory_page_tokens_est"], 1),
                fmt_num(summ["mean_max_memory_page_tokens_est"], 1),
                fmt_num(summ["mean_rounds"], 1),
                fmt_num(summ["mean_actual_tools"], 1),
            ]
        )
    return out


def method_overlap_tables(rows: list[dict[str, Any]]) -> tuple[list[list[Any]], list[list[Any]]]:
    by_method: dict[str, dict[str, bool]] = {}
    for method in [run["key"] for run in RUNS]:
        by_method[method] = {r["id"]: r["correct"] for r in rows if r["method"] == method}
    primary = by_method[PRIMARY_KEY]
    primary_rows: list[list[Any]] = []
    for run in RUNS:
        if run["key"] == PRIMARY_KEY:
            continue
        other = by_method[run["key"]]
        ids = sorted(set(primary) & set(other), key=lambda x: int(x) if x.isdigit() else x)
        mem_only = sum(1 for item_id in ids if primary[item_id] and not other[item_id])
        other_only = sum(1 for item_id in ids if other[item_id] and not primary[item_id])
        both_correct = sum(1 for item_id in ids if primary[item_id] and other[item_id])
        both_wrong = sum(1 for item_id in ids if not primary[item_id] and not other[item_id])
        primary_rows.append([run["label"], both_correct, "mem_v2 +" + str(mem_only), "对照 +" + str(other_only), both_wrong])

    matrix_rows: list[list[Any]] = []
    methods = [run["key"] for run in RUNS]
    labels = {run["key"]: run["label"] for run in RUNS}
    for m1 in methods:
        row = [labels[m1]]
        for m2 in methods:
            ids = set(by_method[m1]) & set(by_method[m2])
            row.append(sum(1 for item_id in ids if by_method[m1][item_id] and by_method[m2][item_id]))
        matrix_rows.append(row)
    return primary_rows, matrix_rows


def build_memory_page_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    page_rows: list[dict[str, Any]] = []
    for row in rows:
        if row.get("method") != PRIMARY_KEY:
            continue
        token_values = [
            int(x)
            for x in str(row.get("memory_page_tokens_est_list") or "").split(";")
            if x.strip()
        ]
        char_values = [
            int(x)
            for x in str(row.get("memory_page_chars_list") or "").split(";")
            if x.strip()
        ]
        for idx, tokens in enumerate(token_values, start=1):
            chars = char_values[idx - 1] if idx - 1 < len(char_values) else None
            page_rows.append(
                {
                    "method": row.get("method"),
                    "method_label": row.get("method_label"),
                    "id": row.get("id"),
                    "correct": row.get("correct"),
                    "confidence": row.get("confidence"),
                    "page_num": idx,
                    "page_tokens_est": tokens,
                    "page_chars": chars,
                    "sample_memory_page_count": row.get("memory_page_count"),
                    "sample_memory_calls": row.get("memory_calls"),
                    "sample_total_rounds": row.get("total_rounds"),
                    "sample_actual_tool_calls": row.get("actual_tool_calls"),
                    "sample_shared_memory_tokens_est": row.get("shared_memory_tokens_est"),
                    "trajectory_path": row.get("trajectory_path"),
                }
            )
    return page_rows


def write_csvs(
    rows: list[dict[str, Any]],
    bucket_csv: Path,
    sample_csv: Path,
    memory_page_csv: Path,
) -> None:
    sample_fields = [
        "method",
        "method_label",
        "id",
        "correct",
        "judgement",
        "judge_mode",
        "confidence",
        "termination",
        "has_prediction",
        "prediction_is_no_answer",
        "total_rounds",
        "total_rounds_source",
        "tool_call_rounds",
        "tool_call_rounds_source",
        "actual_tool_calls",
        "search_calls",
        "visit_calls",
        "memory_calls",
        "other_tool_calls",
        "tool_result_messages",
        "message_count",
        "assistant_messages",
        "trajectory_chars",
        "memory_page_count",
        "shared_memory_chars",
        "shared_memory_tokens_est",
        "shared_memory_page_count_observed",
        "memory_page_tokens_est_list",
        "memory_page_chars_list",
        "mean_memory_page_tokens_est",
        "max_memory_page_tokens_est",
        "result_context_tokens_est",
        "full_trajectory_tokens_est",
        "assistant_tokens_est",
        "tool_result_tokens_est",
        "search_result_tokens_est",
        "visit_result_tokens_est",
        "memory_result_tokens_est",
        "ctx_saved_tokens_est",
        "context_compression_ratio",
        "ctx_management_triggered",
        "ctx_management_trigger_rule",
        "total_process_time",
        "trajectory_path",
        "raw_path",
        "log_dir",
    ]
    with sample_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sample_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in sample_fields})

    bucket_fields = [
        "metric",
        "method",
        "bucket",
        "n",
        "correct",
        "accuracy",
        "mean_rounds",
        "mean_actual_tools",
        "mean_memory_calls",
        "mean_confidence",
        "mean_time",
    ]
    with bucket_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=bucket_fields)
        writer.writeheader()
        for metric, buckets in [
            ("total_rounds", ROUND_BUCKETS),
            ("actual_tool_calls", TOOL_BUCKETS),
            ("search_calls", SEARCH_BUCKETS),
            ("visit_calls", VISIT_BUCKETS),
            ("confidence", CONFIDENCE_BUCKETS),
            ("memory_calls", MEMORY_CALL_BUCKETS),
            ("memory_page_count", MEMORY_PAGE_BUCKETS),
            ("mean_memory_page_tokens_est", MEMORY_PAGE_TOKEN_BUCKETS),
        ]:
            for method in [run["key"] for run in RUNS]:
                mrows = [r for r in rows if r["method"] == method]
                for label in [b[2] for b in buckets] + ["missing"]:
                    group = [r for r in mrows if bucket_value(r.get(metric), buckets) == label]
                    if not group:
                        continue
                    summ = summarize_group(group)
                    writer.writerow(
                        {
                            "metric": metric,
                            "method": method,
                            "bucket": label,
                            "n": summ["n"],
                            "correct": summ["correct"],
                            "accuracy": summ["accuracy"],
                            "mean_rounds": summ["mean_rounds"],
                            "mean_actual_tools": summ["mean_actual_tools"],
                            "mean_memory_calls": summ["mean_memory_calls"],
                            "mean_confidence": summ["mean_confidence"],
                            "mean_time": summ["mean_time"],
                        }
                    )
        for metric in [
            "total_rounds",
            "actual_tool_calls",
            "search_calls",
            "visit_calls",
            "confidence",
            "memory_calls",
            "memory_page_count",
            "mean_memory_page_tokens_est",
        ]:
            for method in [run["key"] for run in RUNS]:
                mrows = [r for r in rows if r["method"] == method]
                for quartile, value_range, group in quartile_groups(mrows, metric):
                    summ = summarize_group(group)
                    writer.writerow(
                        {
                            "metric": f"{metric}_quartile",
                            "method": method,
                            "bucket": f"{quartile}:{value_range}",
                            "n": summ["n"],
                            "correct": summ["correct"],
                            "accuracy": summ["accuracy"],
                            "mean_rounds": summ["mean_rounds"],
                            "mean_actual_tools": summ["mean_actual_tools"],
                            "mean_memory_calls": summ["mean_memory_calls"],
                            "mean_confidence": summ["mean_confidence"],
                            "mean_time": summ["mean_time"],
                        }
                    )

    page_fields = [
        "method",
        "method_label",
        "id",
        "correct",
        "confidence",
        "page_num",
        "page_tokens_est",
        "page_chars",
        "sample_memory_page_count",
        "sample_memory_calls",
        "sample_total_rounds",
        "sample_actual_tool_calls",
        "sample_shared_memory_tokens_est",
        "trajectory_path",
    ]
    with memory_page_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=page_fields)
        writer.writeheader()
        for row in build_memory_page_rows(rows):
            writer.writerow({k: row.get(k) for k in page_fields})


def build_markdown(rows: list[dict[str, Any]], summaries: dict[str, dict[str, Any]]) -> str:
    method_order = [run["key"] for run in RUNS]
    by_method = {method: [r for r in rows if r["method"] == method] for method in method_order}
    primary_rows = by_method[PRIMARY_KEY]

    lines: list[str] = []
    lines.append("# GLM-4.7 BrowseComp eval200 轨迹统计")
    lines.append("")
    lines.append(f"生成日期：{date.today().isoformat()}")
    lines.append("")
    lines.append("## 口径说明")
    lines.append("")
    lines.append("- 统计对象：同一组 BrowseComp eval200 样本上的 5 个 GLM-4.7 运行结果。")
    lines.append("- 主结果：`budget64k_mem_v2`；其余 `naive`、`budget64k_discard`、`budget64k_recent5`、`budget64k_sum` 作为对照。")
    lines.append("- 正确性：使用同目录 `*_scored.jsonl` 中 `correct` 字段；总体 accuracy 的分母固定为 200，未产出答案样本按错误计。")
    lines.append("- `total_rounds`：优先使用结果文件字段；缺失时从日志 `metadata` 或轨迹中的 assistant 消息数推导。")
    lines.append("- `tool_call_rounds`：发生工具调用的 assistant 轮数；这不是实际工具调用条数。")
    lines.append("- `actual_tool_calls`：优先使用日志 `debug_data.tool_usage` 的 `search + visit + memory + other`，表示展开后的函数调用数量。")
    lines.append("- `message_count` / `trajectory_chars` 取日志完整轨迹；`mem_v2` 结果文件中的 `messages` 可能只是压缩后的当前上下文，因此完整轨迹以 logs 为准。")
    lines.append("- `ctx_management_triggered`：仅对非 naive 策略统计。`discard` 以最终上下文出现 `[tool_response_truncated]` 为触发；`recent5/sum` 以最终结果 `messages` 短于日志完整轨迹为触发；`mem_v2` 以 `memory_page_count > 0` 或上下文截断 notice 为触发。")
    lines.append(f"- `*_tokens_est`：token 规模估算，不是 API usage。当前计数器为 `{TOKEN_COUNTER_NAME}`；由于原始结果中的 `token_count` 为 0/缺失，真实处理 token 数无法从现有日志精确恢复。")
    lines.append("- `shared_memory_tokens_est` / `memory_page_tokens_est` 统计的是最终保存并注入 live context 的 memory 摘要文本规模；运行时被 flush 的 raw window page 未完整落盘，因此不能精确统计 raw memory page token。")
    lines.append("- `completed accuracy` 只在有 prediction 的样本上计算，用于区分运行失败和答案质量；论文主表建议仍使用 200 题总 accuracy。")
    lines.append("")
    lines.append("## 数据源")
    lines.append("")
    source_rows = []
    for run in RUNS:
        info = summaries[run["key"]]
        source_rows.append(
            [
                run["label"],
                md_anchor(info["raw_path"]),
                md_anchor(info["scored_path"]),
                md_anchor(info["log_dir"]),
            ]
        )
    lines.append(table(["设置", "结果文件", "评分文件", "日志目录"], source_rows))
    lines.append("")

    lines.append("## 总体对照表")
    lines.append("")
    overall_rows = []
    for run in RUNS:
        method = run["key"]
        summ = summarize_group(by_method[method])
        summary = summaries[method]["summary"]
        overall_rows.append(
            [
                run["label"],
                summ["n"],
                summ["correct"],
                pct(summ["accuracy"]),
                pct(summary.get("confidence_half_width")),
                f"{summ['answered']}/{summ['n']}",
                pct(summ["completed_accuracy"]),
                summ["final_answer"],
                summ["no_answer"],
                summ["missing_prediction"],
            ]
        )
    lines.append(
        table(
            [
                "设置",
                "n",
                "正确数",
                "Accuracy %",
                "CI half-width",
                "有 prediction",
                "Completed Acc %",
                "final answer",
                "no answer found",
                "missing pred",
            ],
            overall_rows,
        )
    )
    lines.append("")
    lines.append("结论：GLM-4.7 在这 5 组设置中，`budget64k_sum` 的总体 accuracy 最高（56.5%），`budget64k_mem_v2` 次之（55.0%）。相对 `naive`，`mem_v2` 提升 12.5 个百分点；相对 `discard` 提升 6.0 个百分点；相对 `recent5` 提升 3.5 个百分点。")
    lines.append("")

    lines.append("## 轨迹与工具使用总览")
    lines.append("")
    traj_rows = []
    for run in RUNS:
        summ = summarize_group(by_method[run["key"]])
        traj_rows.append(
            [
                run["label"],
                summ["rounds_n"],
                fmt_num(summ["mean_rounds"], 2),
                fmt_num(summ["median_rounds"], 1),
                fmt_num(summ["p90_rounds"], 1),
                fmt_num(summ["max_rounds"], 1),
                fmt_num(summ["mean_tool_rounds"], 2),
                fmt_num(summ["mean_actual_tools"], 2),
                fmt_num(summ["mean_search"], 2),
                fmt_num(summ["mean_visit"], 2),
                fmt_num(summ["mean_memory_calls"], 2),
                fmt_num(summ["mean_time"], 2),
            ]
        )
    lines.append(
        table(
            [
                "设置",
                "轨迹可用 n",
                "平均轮数",
                "中位轮数",
                "P90 轮数",
                "最大轮数",
                "平均工具轮",
                "平均实际工具调用",
                "平均 search",
                "平均 visit",
                "平均 memory",
                "平均耗时(s)",
            ],
            traj_rows,
        )
    )
    lines.append("")
    lines.append("观察：更强的上下文管理策略往往允许模型跑出更长轨迹，`sum` 与 `mem_v2` 的平均轮数和实际工具调用明显高于 `naive/discard/recent5`。但更长轨迹不是单调带来更高正确率；它同时反映了样本难度和搜索迷航。")
    lines.append("")

    lines.append("## 触发 Context Management 后的正确率")
    lines.append("")
    lines.append("这里统计的是策略实际改变最终 live context 后的样本表现，因此不包含 `naive`。触发判定使用各策略在结果态中留下的可观测标记，详见口径说明。")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "触发判定",
                "触发 n",
                "触发正确数",
                "触发 Acc %",
                "触发平均轮数",
                "触发平均工具调用",
                "触发平均 memory",
                "触发平均 confidence",
                "未触发 n",
                "未触发正确数",
                "未触发 Acc %",
                "未触发平均轮数",
                "未触发平均工具调用",
                "未触发平均 memory",
                "未触发平均 confidence",
                "未知 n",
                "触发-未触发百分点",
            ],
            ctx_management_rows(rows, method_order),
        )
    )
    lines.append("")
    lines.append("解释：触发 context management 的样本通常更长、更难，因此触发后 accuracy 不能直接解释为策略本身的因果收益；更合适的写法是“在触发上下文管理的长程样本子集上，各策略仍能保持多少正确率”。")
    lines.append("")

    lines.append("## Confidence 与正确率")
    lines.append("")
    lines.append("### 正确/错误样本的平均 confidence")
    lines.append("")
    lines.append(
        table(
            ["设置", "正确 n", "正确平均 confidence", "错误/未回答 n", "错误/未回答平均 confidence", "差值"],
            confidence_correct_wrong_summary(rows, method_order),
        )
    )
    lines.append("")
    lines.append("### 按 confidence 分桶")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "confidence 桶",
                "n",
                "正确数",
                "Accuracy %",
                "平均 confidence",
                "平均轮数",
                "平均实际工具调用",
            ],
            confidence_bucket_rows(rows, method_order),
        )
    )
    lines.append("")
    lines.append("### 各设置内部 confidence 四分位")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "四分位",
                "confidence 范围",
                "n",
                "正确数",
                "Accuracy %",
                "平均轮数",
                "平均实际工具调用",
                "平均 memory",
                "平均 confidence",
            ],
            confidence_quartile_rows(rows, method_order),
        )
    )
    lines.append("")

    lines.append("## 触发 Context Management 后的 Confidence 与正确率")
    lines.append("")
    lines.append("### 触发/未触发状态下按 confidence 分桶")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "CM 状态",
                "confidence 桶",
                "n",
                "正确数",
                "Accuracy %",
                "平均 confidence",
                "平均轮数",
            ],
            ctx_management_confidence_bucket_rows(rows, method_order),
        )
    )
    lines.append("")

    lines.append("## 正确 vs 错误")
    lines.append("")
    lines.append("### 所有设置")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "分组",
                "n",
                "平均轮数",
                "中位轮数",
                "平均实际工具调用",
                "平均 search",
                "平均 visit",
                "平均 memory",
                "平均耗时(s)",
                "平均 judge confidence",
            ],
            correct_vs_wrong_rows_by_method(rows, method_order),
        )
    )
    lines.append("")
    lines.append("### mem_v2 主结果摘录")
    lines.append("")
    lines.append(
        table(
            [
                "分组",
                "n",
                "平均轮数",
                "中位轮数",
                "平均实际工具调用",
                "平均 search",
                "平均 visit",
                "平均 memory",
                "平均耗时(s)",
                "平均 judge confidence",
            ],
            correct_vs_wrong_rows(primary_rows),
        )
    )
    lines.append("")

    lines.append("### 所有设置相关性")
    lines.append("")
    lines.append("下表为 `correct` 与指标的 Pearson point-biserial correlation，负值表示指标越大，正确率越低。")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "rounds",
                "tools",
                "search",
                "visit",
                "time",
                "messages",
                "chars",
            ],
            correlation_rows_by_method(rows, method_order),
        )
    )
    lines.append("")

    lines.append("## 随轨迹增长的正确率")
    lines.append("")
    lines.append("### 固定轮数分桶：所有设置")
    lines.append("")
    lines.append(
        table(
            ["设置", "total_rounds 桶", "n", "正确数", "Accuracy %", "平均轮数", "平均实际工具调用", "平均 memory", "平均耗时(s)"],
            bucket_table(rows, method_order, "total_rounds", ROUND_BUCKETS),
        )
    )
    lines.append("")
    lines.append("### 各设置内部四分位分桶")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "四分位",
                "total_rounds 范围",
                "n",
                "正确数",
                "Accuracy %",
                "平均轮数",
                "平均实际工具调用",
                "平均 memory",
                "平均 confidence",
            ],
            quartile_bucket_rows_by_method(rows, method_order, "total_rounds"),
        )
    )
    lines.append("")
    lines.append("### Q1 到 Q4 变化摘要")
    lines.append("")
    lines.append(
        table(
            ["设置", "Q1 范围", "Q1 Acc %", "Q4 范围", "Q4 Acc %", "Q4-Q1 百分点"],
            quartile_drop_rows(rows, method_order, "total_rounds"),
        )
    )
    lines.append("")
    lines.append("结论：5 个设置都呈现明显的长轨迹退化。不同策略的绝对 accuracy 不同，但各自内部从短轨迹到长轨迹都大幅下降，说明轨迹增长更多是在标记困难样本和搜索失败，而不是简单地“搜得越多越对”。")
    lines.append("")

    lines.append("## 随工具调用增长的正确率")
    lines.append("")
    lines.append("### 实际工具调用分桶：所有设置")
    lines.append("")
    lines.append(
        table(
            ["设置", "actual_tool_calls 桶", "n", "正确数", "Accuracy %", "平均轮数", "平均实际工具调用", "平均 memory", "平均耗时(s)"],
            bucket_table(rows, method_order, "actual_tool_calls", TOOL_BUCKETS),
        )
    )
    lines.append("")
    lines.append("### 各设置内部四分位分桶")
    lines.append("")
    lines.append(
        table(
            [
                "设置",
                "四分位",
                "actual_tool_calls 范围",
                "n",
                "正确数",
                "Accuracy %",
                "平均轮数",
                "平均实际工具调用",
                "平均 memory",
                "平均 confidence",
            ],
            quartile_bucket_rows_by_method(rows, method_order, "actual_tool_calls"),
        )
    )
    lines.append("")
    lines.append("### Q1 到 Q4 变化摘要")
    lines.append("")
    lines.append(
        table(
            ["设置", "Q1 范围", "Q1 Acc %", "Q4 范围", "Q4 Acc %", "Q4-Q1 百分点"],
            quartile_drop_rows(rows, method_order, "actual_tool_calls"),
        )
    )
    lines.append("")

    lines.append("## Search / Visit 分解")
    lines.append("")
    lines.append("### 按 search 调用数分桶")
    lines.append("")
    lines.append(
        table(
            ["设置", "search_calls 桶", "n", "正确数", "Accuracy %", "平均轮数", "平均实际工具调用", "平均 memory", "平均耗时(s)"],
            bucket_table(rows, method_order, "search_calls", SEARCH_BUCKETS),
        )
    )
    lines.append("")
    lines.append("### 按 visit 调用数分桶")
    lines.append("")
    lines.append(
        table(
            ["设置", "visit_calls 桶", "n", "正确数", "Accuracy %", "平均轮数", "平均实际工具调用", "平均 memory", "平均耗时(s)"],
            bucket_table(rows, method_order, "visit_calls", VISIT_BUCKETS),
        )
    )
    lines.append("")

    lines.append("## mem_v2 记忆相关统计")
    lines.append("")
    lines.append("### Memory page 数量与最终可见 memory token 规模")
    lines.append("")
    mem_rows = []
    for label in [b[2] for b in MEMORY_PAGE_BUCKETS] + ["missing"]:
        group = [r for r in primary_rows if bucket_value(r.get("memory_page_count"), MEMORY_PAGE_BUCKETS) == label]
        if not group:
            continue
        summ = summarize_group(group)
        mem_rows.append(
            [
                label,
                summ["n"],
                summ["correct"],
                pct(summ["accuracy"]),
                fmt_num(summ["mean_rounds"], 1),
                fmt_num(summ["mean_actual_tools"], 1),
                fmt_num(mean([r["shared_memory_chars"] for r in group]), 1),
                fmt_num(summ["mean_shared_memory_tokens_est"], 1),
                fmt_num(summ["median_shared_memory_tokens_est"], 1),
                fmt_num(summ["p90_shared_memory_tokens_est"], 1),
                fmt_num(summ["mean_memory_page_tokens_est"], 1),
                fmt_num(summ["mean_max_memory_page_tokens_est"], 1),
                fmt_num(summ["mean_time"], 1),
            ]
        )
    lines.append(
        table(
            [
                "memory_page_count 桶",
                "n",
                "正确数",
                "Accuracy %",
                "平均轮数",
                "平均实际工具调用",
                "平均 shared_memory 字符",
                "平均 shared_memory token(est)",
                "中位 shared_memory token(est)",
                "P90 shared_memory token(est)",
                "平均 page token(est)",
                "平均最大 page token(est)",
                "平均耗时(s)",
            ],
            mem_rows,
        )
    )
    lines.append("")
    lines.append("上表的 token 规模来自最终 `shared_memory` 摘要文本；它衡量 memory 被重新注入 live context 时占用的规模，而不是被压缩前 raw window 的总规模。")
    lines.append("")
    lines.append("### Memory page token 分桶")
    lines.append("")
    memory_page_rows = build_memory_page_rows(rows)
    lines.append(
        table(
            [
                "page token(est) 桶",
                "page n",
                "样本 n",
                "page 所属样本正确数",
                "Page-level Acc %",
                "平均 page token(est)",
                "平均 page 字符",
                "样本平均 page_count",
            ],
            memory_page_token_bucket_rows(memory_page_rows),
        )
    )
    lines.append("")
    lines.append("这里以 page 为单位展开，因此同一个样本有多个 page 时会贡献多行；`Page-level Acc %` 是这些 page 所属样本的正确率，主要用于观察大 page 是否集中在困难样本上。")
    lines.append("")
    lines.append("### Memory call 后的正确率")
    lines.append("")
    lines.append(
        table(
            [
                "分组",
                "n",
                "正确数",
                "Accuracy %",
                "平均轮数",
                "平均实际工具调用",
                "平均 memory calls",
                "平均 shared_memory token(est)",
                "平均 memory result token(est)",
                "平均 confidence",
            ],
            memory_call_summary_rows(rows),
        )
    )
    lines.append("")
    lines.append("### 按 memory tool 调用次数分桶")
    lines.append("")
    lines.append(
        table(
            [
                "memory_calls 桶",
                "n",
                "正确数",
                "Accuracy %",
                "平均轮数",
                "平均实际工具调用",
                "平均 shared_memory token(est)",
                "平均 memory result token(est)",
                "平均 confidence",
            ],
            memory_call_bucket_rows(rows),
        )
    )
    lines.append("")
    lines.append("### Memory page 存在性 × memory tool 调用")
    lines.append("")
    lines.append(
        table(
            [
                "分组",
                "n",
                "正确数",
                "Accuracy %",
                "平均轮数",
                "平均实际工具调用",
                "平均 memory calls",
                "平均 shared_memory token(est)",
                "平均 memory result token(est)",
                "平均 confidence",
            ],
            memory_page_call_cross_rows(rows),
        )
    )
    lines.append("")
    lines.append("这个交叉表区分“触发后生成了 memory page”与“模型主动调用 memory tool 回看 page”。少量 `无 page / 调用过` 表示模型尝试调用 memory tool，但当时没有可检索 page。")
    lines.append("")
    lines.append("解释：`memory_page_count` 不是随机处理变量，而是上下文压力触发后的结果。因此它更适合被解释为“长程/困难/可能失控”的代理指标，不能直接推出 memory 导致准确率下降。")
    lines.append("")

    lines.append("## 方法间互补性")
    lines.append("")
    primary_overlap, matrix_rows = method_overlap_tables(rows)
    lines.append("### mem_v2 与每个对照的胜负互补")
    lines.append("")
    lines.append(table(["对照设置", "共同正确", "仅 mem_v2 正确", "仅对照正确", "共同错误"], primary_overlap))
    lines.append("")
    matrix_headers = ["共同正确数"] + [run["label"] for run in RUNS]
    lines.append("### 共同正确矩阵")
    lines.append("")
    lines.append(table(matrix_headers, matrix_rows))
    lines.append("")

    lines.append("## 可直接写入论文的表格建议")
    lines.append("")
    lines.append("1. 主结果表：使用“总体对照表”中的 `Accuracy %`、`CI half-width`、`final answer/no answer/missing`。")
    lines.append("2. Long-horizon 图：用 `total_rounds` 固定分桶表或 `glm47_browsecomp_trajectory_bucket_stats.csv` 画 x=round bucket、y=accuracy。")
    lines.append("3. Tool-use 图：用 `actual_tool_calls` 分桶，必要时再拆成 `search_calls` 与 `visit_calls`。")
    lines.append("4. 记忆分析图：只对 `mem_v2` 使用 `memory_page_count`、`memory_calls`、`memory_page_tokens_est` 分桶；正文中强调这是条件性触发指标。")
    lines.append("5. 互补性分析：用 `mem_v2` vs `sum/recent5/discard/naive` 的仅一方正确数量，说明不同上下文策略会改变解题路径，而不只是整体准确率平移。")
    lines.append("")

    lines.append("## 生成文件")
    lines.append("")
    lines.append("- Markdown：`glm47_browsecomp_trajectory_stats.md`")
    lines.append("- 逐题明细：`glm47_browsecomp_trajectory_per_sample.csv`")
    lines.append("- 分桶明细：`glm47_browsecomp_trajectory_bucket_stats.csv`")
    lines.append("- Memory page 明细：`glm47_browsecomp_memory_pages.csv`")
    lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    rows, summaries = collect_rows()
    sample_csv = RESULTS / "glm47_browsecomp_trajectory_per_sample.csv"
    bucket_csv = RESULTS / "glm47_browsecomp_trajectory_bucket_stats.csv"
    memory_page_csv = RESULTS / "glm47_browsecomp_memory_pages.csv"
    md_path = RESULTS / "glm47_browsecomp_trajectory_stats.md"
    write_csvs(rows, bucket_csv, sample_csv, memory_page_csv)
    md_path.write_text(build_markdown(rows, summaries), encoding="utf-8")
    print(f"Wrote {md_path}")
    print(f"Wrote {sample_csv}")
    print(f"Wrote {bucket_csv}")
    print(f"Wrote {memory_page_csv}")


if __name__ == "__main__":
    main()
