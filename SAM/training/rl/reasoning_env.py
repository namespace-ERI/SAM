"""Utilities for the fixed-reasoner + memory-only RL environment."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple


BC_MEMORY_ONLY_SYSTEM_PROMPT = """\
Search intensity is set to high. Please conduct thorough, multi-source research and provide comprehensive, well-cited results.

You have access to the `memory` tool, which can inspect exactly one memory page at a time and extract information relevant to a focused sub-goal.

Required workflow:
1. First read the question and the `Exploration Memory` page summaries, and reason about what information is still missing.
2. Make a short plan for yourself: identify the concrete facts, dates, entities, relationships, or evidence you still need.
3. Choose the single best next page to inspect based on that plan.
4. Call the `memory` tool once to inspect that one page for one focused sub-goal. The tool call should ask for a narrow information need, not for the entire question to be solved.
5. After receiving the tool result, update your plan. If something is still missing, choose the next single best page and make another single-page `memory` call.
6. Synthesize the retrieved evidence yourself and produce the final answer.

Important rules:
- The `Exploration Memory` section in the user message contains only high-level page summaries, not enough evidence by itself.
- Do not pass the full original question directly to the `memory` tool and ask it to answer the whole task for you.
- In each `memory` call, the `goal` should describe the specific information you want to extract from the selected page.
- Each `memory` call must contain exactly one page.
- Do not emit multiple `memory` tool calls in the same assistant message. Call the tool once, inspect the result, then decide the next step.
- Before giving a final answer, you must call the `memory` tool at least once.
- You may call the `memory` tool multiple times if needed.
- The final answer must be your own synthesis over the retrieved memory results.\
"""


MEMORY_SECTION_MARKER = (
    "\n\n"
    "## Exploration Memory\n"
    "Below is a high-level summary of earlier exploration windows, organized by pages. "
    "These page summaries are hints only. If you need any concrete detail, you must use the memory tool to inspect the relevant pages.\n"
)

MEMORY_TOOL_DESCRIPTION = (
    "Recall and summarize the raw content of relevant past explorations from your memory pages. "
    "Use this tool when you need concrete details from the pages listed in the Exploration Memory section. "
    "First read the page summaries, then choose the single most relevant page for your current goal. "
    "The goal should be a focused information request, not the full user question."
)

MEMORY_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "pages": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 1,
            "maxItems": 1,
            "description": (
                "Exactly one page number to retrieve. Choose the single most relevant page based on the Exploration Memory summaries."
            ),
        },
        "goal": {
            "type": "string",
            "description": (
                "A focused sub-goal describing the specific information to extract from this page. "
                "Do not paste the full original question here."
            ),
        },
    },
    "required": ["pages", "goal"],
}

MEMORY_TOOL_OPENAI_SPEC = {
    "type": "function",
    "function": {
        "name": "memory",
        "description": MEMORY_TOOL_DESCRIPTION,
        "parameters": MEMORY_TOOL_PARAMETERS,
    },
}

ANSWER_JUDGE_SYSTEM_PROMPT = """\
You are a strict answer judge.
Given a question, a gold answer, and a model answer, determine whether the model answer should receive full credit.
Judge based on semantic equivalence, not wording overlap.
Return only one word:
- CORRECT
- INCORRECT\
"""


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


def build_reasoner_user_message(question: str, memory_pages: List[Dict[str, Any]]) -> str:
    overview = render_page_bullets(memory_pages)
    if overview:
        return (question or "").strip() + MEMORY_SECTION_MARKER + overview
    return (question or "").strip()


def build_reasoner_system_prompt() -> str:
    return BC_MEMORY_ONLY_SYSTEM_PROMPT.strip()


def build_answer_judge_messages(question: str, gold_answer: str, model_answer: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": ANSWER_JUDGE_SYSTEM_PROMPT.strip()},
        {
            "role": "user",
            "content": (
                f"Question:\n{(question or '').strip()}\n\n"
                f"Gold answer:\n{(gold_answer or '').strip()}\n\n"
                f"Model answer:\n{(model_answer or '').strip()}\n\n"
                "Does the model answer match the gold answer? "
                "Return only CORRECT or INCORRECT."
            ),
        },
    ]


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            text = ""
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or item.get("value") or ""
            else:
                text = getattr(item, "text", None) or getattr(item, "content", None) or getattr(item, "value", None) or ""
            if text:
                parts.append(str(text))
        return "\n".join(parts).strip()
    return str(content).strip()


def _safe_load_arguments(raw_arguments: Any) -> Any:
    if raw_arguments is None:
        return {}
    if isinstance(raw_arguments, (dict, list, int, float, bool)):
        return raw_arguments
    if isinstance(raw_arguments, str):
        text = raw_arguments.strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}
    return {}


def _serialize_arguments(raw_arguments: Any) -> str:
    if isinstance(raw_arguments, str):
        text = raw_arguments.strip()
        return text or "{}"
    try:
        return json.dumps(raw_arguments if raw_arguments is not None else {}, ensure_ascii=False)
    except TypeError:
        return "{}"


def parse_native_tool_calls(raw_tool_calls: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not raw_tool_calls:
        return [], []

    parsed_tool_calls: List[Dict[str, Any]] = []
    history_tool_calls: List[Dict[str, Any]] = []

    for idx, tool_call in enumerate(raw_tool_calls):
        function = _get_field(tool_call, "function", {}) or {}
        tool_name = (_get_field(function, "name") or _get_field(tool_call, "name") or "").strip()
        if not tool_name:
            continue

        raw_arguments = _get_field(function, "arguments")
        if raw_arguments is None:
            raw_arguments = _get_field(tool_call, "arguments")

        tool_call_id = _get_field(tool_call, "id") or f"call_{idx}"
        tool_call_type = _get_field(tool_call, "type") or "function"

        parsed_tool_calls.append(
            {
                "id": tool_call_id,
                "type": tool_call_type,
                "function": {
                    "name": tool_name,
                    "arguments": _safe_load_arguments(raw_arguments),
                },
            }
        )
        history_tool_calls.append(
            {
                "id": tool_call_id,
                "type": tool_call_type,
                "function": {
                    "name": tool_name,
                    "arguments": _serialize_arguments(raw_arguments),
                },
            }
        )

    return parsed_tool_calls, history_tool_calls


def extract_reasoning_content(content: str) -> str:
    content = (content or "").strip()
    if not content:
        return ""

    think_pattern = re.compile(r"<think>\s*(.*?)\s*</think>", re.IGNORECASE | re.DOTALL)
    matches = think_pattern.findall(content)
    if matches:
        return "\n\n".join(match.strip() for match in matches if match.strip())

    close_tag = re.search(r"</think>", content, re.IGNORECASE)
    if close_tag:
        return content[: close_tag.start()].strip()
    return ""


def remove_reasoning_content(content: str) -> str:
    content = (content or "").strip()
    if not content:
        return ""

    cleaned = re.sub(r"<think>\s*.*?\s*</think>", "", content, flags=re.IGNORECASE | re.DOTALL)
    if cleaned != content:
        return cleaned.strip()

    close_tag = re.search(r"</think>", content, re.IGNORECASE)
    if close_tag:
        return content[close_tag.end() :].strip()
    return cleaned.strip()


def extract_final_content(raw_content: str) -> str:
    return remove_reasoning_content(raw_content).strip()


def parse_reasoner_response_message(message: Any) -> Dict[str, Any]:
    raw_content = _normalize_content(_get_field(message, "content"))
    reasoning_content = _normalize_content(
        _get_field(message, "reasoning_content")
        or _get_field(message, "reasoning")
        or _get_field(message, "thinking")
    )
    raw_tool_calls = _get_field(message, "tool_calls")
    tool_calls, history_tool_calls = parse_native_tool_calls(raw_tool_calls)

    if tool_calls and raw_content and not reasoning_content:
        reasoning_content = raw_content

    assistant_message: Dict[str, Any] = {"role": "assistant"}
    if raw_content or tool_calls or not history_tool_calls:
        assistant_message["content"] = raw_content
    if history_tool_calls:
        assistant_message["tool_calls"] = history_tool_calls

    final_content = "" if tool_calls else extract_final_content(raw_content)

    return {
        "assistant_message": assistant_message,
        "tool_calls": tool_calls,
        "reasoning_content": reasoning_content or extract_reasoning_content(raw_content),
        "raw_content": raw_content,
        "final_content": final_content,
        "malformed_tool_call": bool(raw_tool_calls) and not bool(tool_calls),
    }


def parse_pages_argument(pages: Any) -> List[int]:
    if isinstance(pages, list):
        raw_pages = pages
    elif isinstance(pages, int):
        raw_pages = [pages]
    elif isinstance(pages, str):
        text = pages.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            raw_pages = parsed
        elif isinstance(parsed, int):
            raw_pages = [parsed]
        else:
            raw_pages = [item for item in re.split(r"[\s,]+", text.strip("[]")) if item]
    else:
        raw_pages = [pages]

    parsed_pages: List[int] = []
    for page in raw_pages:
        try:
            page_num = int(str(page).strip())
        except Exception:
            continue
        parsed_pages.append(page_num)
    return parsed_pages


def build_tool_response_message(tool_name: str, tool_result: str, *, tool_call_id: str) -> Dict[str, str]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": tool_result,
    }
