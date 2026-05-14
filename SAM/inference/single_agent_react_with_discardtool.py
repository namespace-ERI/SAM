"""
single_agent_react_with_discardtool.py — Shared single-agent ReAct pipeline
with overflow-triggered tool-response discarding for Gizmo backends.
"""

import json
import os
import re
import time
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


NATIVE_TRUNCATED_TOOL_RESPONSE = "[tool_response_truncated]"
QWEN_TRUNCATED_TOOL_RESPONSE = (
    f"<tool_response>\n{NATIVE_TRUNCATED_TOOL_RESPONSE}\n</tool_response>\n"
)
_QWEN_TOOL_RESPONSE_RE = re.compile(
    r"<tool_response>\s*(.*?)\s*</tool_response>",
    flags=re.IGNORECASE | re.DOTALL,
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


class _ToolResponseDiscardContextManagerMixin:
    """Replace tool-response contents with a placeholder once over budget."""

    def __init__(self, max_input_tokens: int, agent_family: str):
        self._max_input_tokens = max(0, int(max_input_tokens))
        self._agent_family = normalize_agent_family(agent_family)
        self._include_native_budget_fields = True
        self._enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None

    def reset(self) -> None:
        return None

    def _placeholder_for(self, message: dict) -> str:
        if self._is_qwen_tool_response_message(message):
            return QWEN_TRUNCATED_TOOL_RESPONSE
        return NATIVE_TRUNCATED_TOOL_RESPONSE

    @staticmethod
    def _is_native_tool_response_message(message: dict) -> bool:
        return message.get("role") == "tool"

    def _is_qwen_tool_response_message(self, message: dict) -> bool:
        if self._agent_family != "qwen" or message.get("role") != "user":
            return False
        content = _stringify_content(message.get("content")).strip()
        return content.lower().startswith("<tool_response>") and bool(
            _QWEN_TOOL_RESPONSE_RE.search(content)
        )

    def _is_tool_response_message(self, message: dict) -> bool:
        return self._is_native_tool_response_message(
            message
        ) or self._is_qwen_tool_response_message(message)

    def _is_already_truncated(self, message: dict) -> bool:
        content = _stringify_content(message.get("content")).strip()
        if self._is_qwen_tool_response_message(message):
            blocks = _QWEN_TOOL_RESPONSE_RE.findall(content)
            return bool(blocks) and all(
                block.strip() == NATIVE_TRUNCATED_TOOL_RESPONSE for block in blocks
            )
        return content == NATIVE_TRUNCATED_TOOL_RESPONSE

    def _truncated_content_for(self, message: dict) -> tuple[str, int]:
        if not self._is_qwen_tool_response_message(message):
            return self._placeholder_for(message), 1

        content = _stringify_content(message.get("content"))
        block_count = len(_QWEN_TOOL_RESPONSE_RE.findall(content)) or 1
        return QWEN_TRUNCATED_TOOL_RESPONSE * block_count, block_count

    def _tool_response_count_for(self, message: dict) -> int:
        if not self._is_tool_response_message(message):
            return 0
        if not self._is_qwen_tool_response_message(message):
            return 1

        content = _stringify_content(message.get("content"))
        return len(_QWEN_TOOL_RESPONSE_RE.findall(content)) or 1

    def _latest_tool_response_round_indices(self, messages: list[dict]) -> set[int]:
        last_response_idx: Optional[int] = None
        for idx, message in enumerate(messages):
            if self._is_tool_response_message(message):
                last_response_idx = idx

        if last_response_idx is None:
            return set()

        keep_indices = {last_response_idx}
        idx = last_response_idx - 1
        while idx >= 0 and self._is_tool_response_message(messages[idx]):
            keep_indices.add(idx)
            idx -= 1
        return keep_indices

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

        managed = [dict(message) for message in messages]
        truncated_count = 0
        preserved_indices = self._latest_tool_response_round_indices(managed)
        preserved_count = sum(
            self._tool_response_count_for(managed[idx]) for idx in preserved_indices
        )

        for idx, message in enumerate(managed):
            if not self._is_tool_response_message(message):
                continue

            if idx in preserved_indices:
                continue

            if self._is_already_truncated(message):
                continue

            message["content"], replacement_count = self._truncated_content_for(message)
            truncated_count += replacement_count

        new_total_tokens = _count_tokens(
            managed,
            self._enc,
            include_native_fields=self._include_native_budget_fields,
        )

        if truncated_count > 0:
            print(
                "[ContextMgmt] Context management threshold reached; replaced "
                f"{truncated_count} older tool responses with [tool_response_truncated] "
                f"and kept the latest tool-response round "
                f"({preserved_count} responses preserved; "
                f"{total_tokens} -> {new_total_tokens} tokens, step={state.step}, "
                f"tool_rounds={state.tool_rounds}, family={self._agent_family})."
            )
        elif preserved_count > 0:
            print(
                "[ContextMgmt] Context management threshold reached; kept the latest "
                "tool-response round and found no older full tool responses to discard "
                f"({preserved_count} responses preserved; "
                f"{total_tokens} -> {new_total_tokens} tokens, step={state.step}, "
                f"tool_rounds={state.tool_rounds}, family={self._agent_family})."
            )
        else:
            print(
                "[ContextMgmt] Warning: context management threshold reached, but there were no "
                "remaining full tool responses to discard."
            )

        if new_total_tokens > self._max_input_tokens:
            print(
                "[ContextMgmt] Warning: input still exceeds the token budget after "
                "discarding older tool responses while keeping the latest tool-response round."
            )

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

    from gizmo_runtime.agents.base_agent import LLMConfig
    from gizmo_runtime.agents.base_agent import ContextManager
    from gizmo_runtime.agents.deepseek_agent import DeepSeekAgent
    from gizmo_runtime.agents.glm_agent import GLMAgent
    from gizmo_runtime.agents.kimi_agent import KimiAgent
    from gizmo_runtime.agents.qwen_agent import QwenAgent
    from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool
    from gizmo_runtime.tools.python_tool import PythonTool

    class ToolResponseDiscardContextManager(
        _ToolResponseDiscardContextManagerMixin,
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
            "context_strategy": "discardtool",
            "agent_family": resolved_family,
            "model": model,
            "base_url": base_url,
            "item_id": item_id,
            "language": language,
        },
    ).attach(agent)
    agent.use(
        ToolResponseDiscardContextManager(
            max_input_tokens=context_management_tokens,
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
