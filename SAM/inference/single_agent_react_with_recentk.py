"""
single_agent_react_with_recentk.py — Shared single-agent ReAct pipeline with
overflow-triggered recent-k tool-turn retention for Gizmo backends.
"""

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, Optional

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional runtime dependency
    tiktoken = None

from agent_tool_utils import (
    CorpusSearcher,
    build_visit_tool,
    count_messages_for_budget,
    format_initial_user_prompt,
    install_hard_context_window_guard,
    normalize_agent_family,
    resolve_context_management_tokens,
    resolve_context_window_tokens,
    resolve_reasoning_output_max_tokens,
    select_system_prompt,
    uses_hle_extra_tools,
)
from aggagent_trajectory import AggAgentTrajectoryRecorder, aggagent_trajectory_path


_QWEN_TOOL_MARKERS = (
    "<tool_call",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)
_QWEN_TOOL_RESPONSE_RE = re.compile(
    r"<tool_response>\s*.*?\s*</tool_response>",
    flags=re.IGNORECASE | re.DOTALL,
)
_QWEN_DROPPED_HISTORY_NOTICE_TITLE = "## Context Management Notice"
_QWEN_DROPPED_HISTORY_NOTICE = (
    f"\n\n{_QWEN_DROPPED_HISTORY_NOTICE_TITLE}\n"
    "Older tool-call/tool-response turns were removed to fit the context budget. "
    "The retained tool results are only the most recent evidence, not a complete "
    "record of all searches or visits. Do not assume earlier leads were fully "
    "resolved just because they are absent; continue verifying uncertain facts "
    "when needed."
)


def _stringify_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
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


def _count_tokens(
    messages: list[dict],
    encoder,
    *,
    include_native_fields: bool = False,
) -> int:
    return count_messages_for_budget(
        messages,
        encoder,
        include_native_fields=include_native_fields,
    )


@dataclass
class _TurnGroup:
    messages: list[dict]


class _RecentKToolTurnContextManagerMixin:
    """Keep only the most recent k tool turns once the prompt exceeds budget."""

    def __init__(
        self,
        max_input_tokens: int,
        keep_recent_turns: int,
        agent_family: str,
    ):
        self._max_input_tokens = max(0, int(max_input_tokens))
        self._keep_recent_turns = max(0, int(keep_recent_turns))
        self._agent_family = normalize_agent_family(agent_family)
        self._include_native_budget_fields = True
        self._enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None

    def reset(self) -> None:
        return None

    def process(self, messages: list[dict], state) -> list[dict]:
        if not messages or self._max_input_tokens <= 0:
            return messages

        total_tokens = _count_tokens(
            messages,
            self._enc,
            include_native_fields=self._include_native_budget_fields,
        )
        if total_tokens <= self._max_input_tokens:
            return messages

        protected, groups, trailing = self._split_messages(messages)
        if not groups:
            print(
                "[ContextMgmt] Warning: context management threshold reached, but there were no "
                "tool turns available for recent-k trimming."
            )
            return messages

        kept_groups = (
            groups[-self._keep_recent_turns :] if self._keep_recent_turns > 0 else []
        )
        dropped_groups = len(groups) - len(kept_groups)
        if dropped_groups > 0:
            protected = self._with_dropped_history_notice(protected, dropped_groups)

        managed = self._compose_messages(protected, kept_groups, trailing)
        new_total_tokens = _count_tokens(
            managed,
            self._enc,
            include_native_fields=self._include_native_budget_fields,
        )

        if dropped_groups > 0:
            print(
                "[ContextMgmt] Context management threshold reached; kept only the most recent "
                f"{len(kept_groups)} tool turns and dropped {dropped_groups} older "
                f"turns ({total_tokens} -> {new_total_tokens} tokens, step={state.step}, "
                f"tool_rounds={state.tool_rounds}, family={self._agent_family})."
            )
        else:
            print(
                "[ContextMgmt] Warning: context management threshold reached, but the current "
                f"history already fits within the recent-k window (k={self._keep_recent_turns})."
            )

        if new_total_tokens > self._max_input_tokens:
            print(
                "[ContextMgmt] Warning: input still exceeds the token budget after "
                f"keeping only the most recent {len(kept_groups)} tool turns."
            )

        return managed

    def _split_messages(
        self,
        messages: list[dict],
    ) -> tuple[list[dict], list[_TurnGroup], list[dict]]:
        user_idx = self._find_first_user_idx(messages)
        if user_idx is None:
            return list(messages), [], []

        protected = list(messages[: user_idx + 1])
        rest = list(messages[user_idx + 1 :])

        groups: list[_TurnGroup] = []
        trailing: list[dict] = []
        current_messages: list[dict] = []
        current_is_tool_turn = False
        has_tool_response = False

        for msg in rest:
            role = msg.get("role")
            if role == "assistant":
                self._flush_group(
                    current_messages,
                    current_is_tool_turn,
                    has_tool_response,
                    groups,
                    trailing,
                )
                current_messages = [msg]
                current_is_tool_turn = self._assistant_starts_tool_turn(msg)
                has_tool_response = False
                continue

            if current_messages and current_is_tool_turn and self._is_tool_response_message(msg):
                current_messages.append(msg)
                has_tool_response = True
                continue

            self._flush_group(
                current_messages,
                current_is_tool_turn,
                has_tool_response,
                groups,
                trailing,
            )
            current_messages = []
            current_is_tool_turn = False
            has_tool_response = False
            trailing.append(msg)

        self._flush_group(
            current_messages,
            current_is_tool_turn,
            has_tool_response,
            groups,
            trailing,
        )

        return protected, groups, trailing

    @staticmethod
    def _flush_group(
        current_messages: list[dict],
        current_is_tool_turn: bool,
        has_tool_response: bool,
        groups: list[_TurnGroup],
        trailing: list[dict],
    ) -> None:
        if not current_messages:
            return
        if current_is_tool_turn and has_tool_response:
            groups.append(_TurnGroup(messages=list(current_messages)))
            return
        trailing.extend(current_messages)

    @staticmethod
    def _find_first_user_idx(messages: list[dict]) -> Optional[int]:
        for idx, msg in enumerate(messages):
            if msg.get("role") == "user":
                return idx
        return None

    def _assistant_starts_tool_turn(self, msg: dict) -> bool:
        if msg.get("role") != "assistant":
            return False

        tool_calls = msg.get("tool_calls") or []
        if isinstance(tool_calls, list) and len(tool_calls) > 0:
            return True

        if self._agent_family != "qwen":
            return False

        content = _stringify_content(msg.get("content")).strip().lower()
        return any(marker in content for marker in _QWEN_TOOL_MARKERS)

    def _is_tool_response_message(self, msg: dict) -> bool:
        if msg.get("role") == "tool":
            return True
        if self._agent_family != "qwen" or msg.get("role") != "user":
            return False
        content = _stringify_content(msg.get("content")).strip()
        return content.lower().startswith("<tool_response>") and bool(
            _QWEN_TOOL_RESPONSE_RE.search(content)
        )

    @staticmethod
    def _compose_messages(
        protected: list[dict],
        groups: list[_TurnGroup],
        trailing: list[dict],
    ) -> list[dict]:
        managed = list(protected)
        for group in groups:
            managed.extend(group.messages)
        managed.extend(trailing)
        return managed

    def _with_dropped_history_notice(
        self,
        protected: list[dict],
        dropped_groups: int,
    ) -> list[dict]:
        if (
            self._agent_family != "qwen"
            or dropped_groups <= 0
            or not protected
        ):
            return protected

        user_idx = self._find_first_user_idx(protected)
        if user_idx is None:
            return protected

        managed = [dict(msg) for msg in protected]
        content = _stringify_content(managed[user_idx].get("content"))
        if _QWEN_DROPPED_HISTORY_NOTICE_TITLE in content:
            return managed

        managed[user_idx]["content"] = f"{content}{_QWEN_DROPPED_HISTORY_NOTICE}"
        return managed


def run_react_agent(
    question: str,
    answer: str = "",
    config=None,
    corpus_searcher: Optional[CorpusSearcher] = None,
    item_id: str = "",
    language: Optional[str] = None,
    log_dir: Optional[str] = None,
    log_name: str = "trajectory",
    agent_family: Optional[str] = None,
) -> Dict:
    if corpus_searcher is None:
        raise ValueError(
            "corpus_searcher (a LocalSearchTool or SearchTool instance) is required "
            "for this pipeline."
        )

    resolved_family = normalize_agent_family(
        agent_family or getattr(config, "agent_family", "qwen")
    )

    from gizmo_runtime.agents.base_agent import ContextManager, LLMConfig
    from gizmo_runtime.agents.deepseek_agent import DeepSeekAgent
    from gizmo_runtime.agents.glm_agent import GLMAgent
    from gizmo_runtime.agents.kimi_agent import KimiAgent
    from gizmo_runtime.agents.qwen_agent import QwenAgent
    from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool
    from gizmo_runtime.tools.python_tool import PythonTool

    class RecentKToolTurnContextManager(
        _RecentKToolTurnContextManagerMixin,
        ContextManager,
    ):
        pass

    agent_classes = {
        "qwen": QwenAgent,
        "glm": GLMAgent,
        "kimi": KimiAgent,
        "deepseek": DeepSeekAgent,
    }
    agent_cls = agent_classes[resolved_family]

    process_start_time = time.time()

    gen_cfg: dict = dict(getattr(config, "llm_generate_cfg", {}) or {})
    reasoning_output_max_tokens = resolve_reasoning_output_max_tokens(
        config,
        corpus_searcher,
    )
    llm_config = LLMConfig(
        max_tokens=gen_cfg.get("max_tokens", reasoning_output_max_tokens),
        temperature=gen_cfg.get("temperature"),
        top_p=gen_cfg.get("top_p"),
        seed=gen_cfg.get("seed"),
        timeout=float(getattr(config, "llm_timeout", 120.0)),
        stream=getattr(config, "llm_stream", None),
        enable_thinking=bool(getattr(config, "enable_thinking", False)),
        reasoning_effort=getattr(config, "reasoning_effort", None) or None,
    )

    api_key = getattr(config, "reasoning_model_api_key", "EMPTY") or "EMPTY"
    base_url = getattr(config, "reasoning_model_base_url", "")
    model = getattr(config, "reasoning_model", "")
    if resolved_family == "deepseek" and (not model or not base_url):
        raise ValueError(
            "DeepSeek runs require explicit reasoning_model and "
            "reasoning_model_base_url. Set REASONING_MODEL and "
            "REASONING_MODEL_BASE_URL, or pass --reasoning_model and "
            "--reasoning_model_base_url."
        )

    visit_tool = build_visit_tool(
        config=config,
        corpus_searcher=corpus_searcher,
        api_key=api_key,
        base_url=base_url,
        model=model,
    )
    use_hle_extra_tools = uses_hle_extra_tools(config)
    context_window_tokens = resolve_context_window_tokens(
        config,
        llm_config.max_tokens,
    )
    context_management_tokens = resolve_context_management_tokens(config)

    tools = [corpus_searcher]
    if use_hle_extra_tools:
        tools.append(
            GoogleScholarTool(
                api_key=getattr(config, "scholar_api_key", "") or None,
            )
        )
    tools.append(visit_tool)
    if use_hle_extra_tools:
        tools.append(PythonTool())

    agent = agent_cls(
        model=model,
        api_key=api_key,
        base_url=base_url,
        system_prompt=select_system_prompt(
            config,
            resolved_family,
            question=question,
            item_id=item_id,
            language=language,
        ),
        tools=tools,
        max_steps=getattr(config, "max_llm_call_per_run", 200),
        max_time_seconds=getattr(config, "max_time_seconds", None),
        llm_config=llm_config,
    )
    initial_user_prompt = format_initial_user_prompt(config, question)
    aggagent_recorder = AggAgentTrajectoryRecorder(
        question=question,
        answer=answer,
        system_prompt=agent.system_prompt,
        metadata={
            "format": "aggagent_openai_messages",
            "context_strategy": "recentk",
            "keep_recent_turns": int(getattr(config, "keep_recent_turns", 10) or 0),
            "agent_family": resolved_family,
            "model": model,
            "base_url": base_url,
            "item_id": item_id,
            "language": language,
        },
    ).attach(agent)
    agent.use(
        RecentKToolTurnContextManager(
            max_input_tokens=context_management_tokens,
            keep_recent_turns=int(getattr(config, "keep_recent_turns", 10) or 0),
            agent_family=resolved_family,
        )
    )
    install_hard_context_window_guard(
        agent,
        context_window_tokens=context_window_tokens,
        encoder=tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None,
        include_native_fields=True,
    )
    agent.run(initial_user_prompt)

    prediction = "No answer found."
    termination = "no answer found"

    if agent.trajectory:
        last_step = agent.trajectory[-1]
        if last_step.final_content:
            prediction = last_step.final_content
            termination = "answer (final assistant response)"

    final_messages = [
        {"role": "system", "content": agent.system_prompt},
        *agent.messages,
    ]

    total_process_time = time.time() - process_start_time

    aggagent_log_path = ""
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        agent.save_trajectory(os.path.join(log_dir, f"{log_name}.json"))
        aggagent_log_path = aggagent_recorder.save(
            aggagent_trajectory_path(log_dir, log_name),
            item_id=item_id,
            prediction=prediction,
            termination=termination,
            total_process_time=total_process_time,
            total_rounds=agent.state.step,
            tool_call_rounds=agent.state.tool_rounds,
        )

    print(
        f"[Stats] Agent: {agent_cls.__name__}, "
        f"Total rounds: {agent.state.step}, "
        f"Tool call rounds: {agent.state.tool_rounds}, "
        f"Time: {total_process_time:.1f}s"
    )

    return {
        "question": question,
        "answer": answer,
        "messages": final_messages,
        "prediction": prediction,
        "termination": termination,
        "token_count": 0,
        "total_process_time": total_process_time,
        "total_rounds": agent.state.step,
        "tool_call_rounds": agent.state.tool_rounds,
        "aggagent_trajectory_path": aggagent_log_path,
    }
