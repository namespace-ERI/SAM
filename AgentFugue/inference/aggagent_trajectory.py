"""Helpers for saving AgentFugue runs in AggAgent-compatible trajectory format.

AggAgent expects each trajectory to be a list of OpenAI-style messages:
system/user/assistant/tool, with assistant tool calls stored in ``tool_calls``
and tool outputs stored as ``role="tool"`` messages.
"""

from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Optional


_FINALIZATION_PROMPT_PREFIXES = (
    "You have reached the maximum number of steps.",
    "Time is running out.",
    "You have used the maximum number of tool calls.",
    "The conversation has reached the context length limit.",
)


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
            else:
                text = str(item)
            if text:
                parts.append(str(text))
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _json_dumps(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value or {}, ensure_ascii=False)
    except TypeError:
        return json.dumps(str(value), ensure_ascii=False)


def _strip_qwen_markup(content: str) -> str:
    text = (content or "").strip()
    if not text:
        return ""
    text = re.sub(
        r"<think>\s*.*?\s*</think>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    close_tag = re.search(r"</think>", text, re.IGNORECASE)
    if close_tag:
        text = text[close_tag.end() :].strip()
    text = re.sub(
        r"<tool_call>\s*.*?\s*</tool_call>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    return text


def _looks_like_finalization_prompt(content: str) -> bool:
    text = (content or "").strip()
    return any(text.startswith(prefix) for prefix in _FINALIZATION_PROMPT_PREFIXES)


class AggAgentTrajectoryRecorder:
    """Record the full, uncompressed agent trajectory through Gizmo hooks."""

    def __init__(
        self,
        *,
        question: str,
        answer: str = "",
        system_prompt: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.question = question
        self.answer = answer
        self.system_prompt = system_prompt
        self.metadata = dict(metadata or {})
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        self.tool_usage: dict[str, int] = {}
        self._pending_tool_calls: list[dict[str, str]] = []
        self._tool_call_counter = 0
        self._seen_finalization_prompts: set[str] = set()

    def attach(self, agent) -> "AggAgentTrajectoryRecorder":
        agent.on("before_llm", self._before_llm)
        agent.on("after_llm", self._after_llm)
        agent.on("after_tool", self._after_tool)
        return self

    def _before_llm(self, state, messages: list[dict]) -> None:
        for message in messages or []:
            if message.get("role") != "user":
                continue
            content = _stringify_content(message.get("content")).strip()
            if not _looks_like_finalization_prompt(content):
                continue
            if content in self._seen_finalization_prompts:
                continue
            self.messages.append({"role": "user", "content": content})
            self._seen_finalization_prompts.add(content)

    def _after_llm(self, state, parsed: dict) -> None:
        parsed = parsed or {}
        if parsed.get("retryable"):
            return
        tool_calls = self._normalize_tool_calls(
            parsed.get("tool_calls") or [],
            step=getattr(state, "step", 0),
        )
        assistant_message = parsed.get("assistant_message") or {}
        content = _stringify_content(assistant_message.get("content")).strip()
        if tool_calls:
            content = _strip_qwen_markup(content)
        else:
            content = _stringify_content(parsed.get("final_content") or content).strip()
            content = _strip_qwen_markup(content)

        message: dict[str, Any] = {
            "role": "assistant",
            "content": content,
        }
        reasoning_content = _stringify_content(
            parsed.get("reasoning_content")
            or assistant_message.get("reasoning_content")
            or assistant_message.get("reasoning")
            or assistant_message.get("thinking")
        ).strip()
        if reasoning_content:
            message["reasoning_content"] = reasoning_content
        reasoning_details = parsed.get("reasoning_details") or assistant_message.get(
            "reasoning_details"
        )
        if reasoning_details:
            message["reasoning_details"] = copy.deepcopy(reasoning_details)
        if tool_calls:
            message["tool_calls"] = [copy.deepcopy(tc) for tc in tool_calls]
            self._pending_tool_calls.extend(
                {
                    "id": str(tc.get("id") or ""),
                    "name": str((tc.get("function") or {}).get("name") or ""),
                }
                for tc in tool_calls
            )

        self.messages.append(message)

    def _after_tool(self, state, tool_name: str, args: dict, result: Any) -> None:
        self.tool_usage[tool_name] = self.tool_usage.get(tool_name, 0) + 1
        pending = self._pop_pending_tool_call(tool_name)
        tool_call_id = pending.get("id") if pending else ""
        if not tool_call_id:
            self._tool_call_counter += 1
            tool_call_id = f"call_{getattr(state, 'step', 0)}_{self._tool_call_counter}"

        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": _stringify_content(result),
            }
        )

    def _normalize_tool_calls(self, tool_calls: list[dict], *, step: int) -> list[dict]:
        normalized: list[dict] = []
        for index, tool_call in enumerate(tool_calls or [], start=1):
            function = tool_call.get("function") or {}
            tool_name = function.get("name") or tool_call.get("name") or ""
            if not tool_name:
                continue
            self._tool_call_counter += 1
            tool_call_id = tool_call.get("id") or f"call_{step}_{self._tool_call_counter}"
            arguments = function.get("arguments")
            if arguments is None:
                arguments = tool_call.get("arguments")
            normalized.append(
                {
                    "id": str(tool_call_id),
                    "type": tool_call.get("type") or "function",
                    "function": {
                        "name": str(tool_name),
                        "arguments": _json_dumps(arguments),
                    },
                }
            )
        return normalized

    def _pop_pending_tool_call(self, tool_name: str) -> dict[str, str]:
        if not self._pending_tool_calls:
            return {}
        for index, pending in enumerate(self._pending_tool_calls):
            if pending.get("name") == tool_name:
                return self._pending_tool_calls.pop(index)
        return self._pending_tool_calls.pop(0)

    def payload(
        self,
        *,
        item_id: str = "",
        prediction: str = "",
        termination: str = "",
        total_process_time: Optional[float] = None,
        total_rounds: Optional[int] = None,
        tool_call_rounds: Optional[int] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        messages = copy.deepcopy(self.messages)
        metadata = copy.deepcopy(self.metadata)
        if total_process_time is not None:
            metadata["total_process_time"] = total_process_time
        if total_rounds is not None:
            metadata["total_rounds"] = total_rounds
        if tool_call_rounds is not None:
            metadata["tool_call_rounds"] = tool_call_rounds
        if extra:
            metadata.update(copy.deepcopy(extra))

        return {
            "id": item_id,
            "question": self.question,
            "answer": self.answer,
            "prediction": prediction,
            "termination": termination,
            "messages": messages,
            "trajectory": messages,
            "debug_data": {
                "full_messages": copy.deepcopy(messages),
                "tool_usage": copy.deepcopy(self.tool_usage),
            },
            "metadata": metadata,
        }

    def save(self, path: str, **payload_kwargs: Any) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.payload(**payload_kwargs), f, ensure_ascii=False, indent=2)
        return path


def aggagent_trajectory_path(log_dir: str, log_name: str) -> str:
    return os.path.join(log_dir, "aggagent", f"{log_name}.json")
