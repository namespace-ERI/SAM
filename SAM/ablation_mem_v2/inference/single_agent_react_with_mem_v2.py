"""
single_agent_react_with_mem_v2.py — Shared single-agent ReAct pipeline with
overflow-triggered page-based memory flushing for Gizmo backends.
"""

from __future__ import annotations

import json
import os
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


MEMORY_SECTION_MARKER = (
    "\n\n"
    "## Exploration Memory\n"
    "Below is a high-level summary of your earlier exploration windows, organized by pages. "
    "Earlier live context may have been removed to fit the context window, but these page "
    "summaries tell you what was explored before.\n"
    "If you need to rely on past exploration details or verify them, use the `memory` tool "
    "to inspect only the relevant pages.\n"
)
MEMORY_SUMMARY_ONLY_SECTION_MARKER = (
    "\n\n"
    "## Exploration Memory\n"
    "Below is a high-level summary of your earlier exploration windows, organized by pages. "
    "Earlier live context may have been removed to fit the context window, but these page "
    "summaries tell you what was explored before.\n"
)
TRUNCATION_NOTICE_TAG = "[Context Window Notice]"
DEFAULT_CONTEXT_WINDOW_TOKENS = 64 * 1024
DEFAULT_PAGE_MAX_TOKENS = 30_000
_QWEN_TOOL_MARKERS = (
    "<tool_call",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)


@dataclass
class _PageChunk:
    raw_content: str
    entry_count: int
    token_count: int


@dataclass
class _TurnGroup:
    messages: list[dict]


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


def _stringify_tool_calls(tool_calls) -> str:
    if not tool_calls:
        return ""
    if isinstance(tool_calls, str):
        return tool_calls
    return json.dumps(tool_calls, ensure_ascii=False, indent=2)


def _assistant_has_tool_call(message: dict) -> bool:
    tool_calls = message.get("tool_calls") or []
    if isinstance(tool_calls, list) and len(tool_calls) > 0:
        return True

    if message.get("role") != "assistant":
        return False

    content = _stringify_content(message.get("content")).strip().lower()
    return any(marker in content for marker in _QWEN_TOOL_MARKERS)


def _stringify_message(message: dict) -> str:
    if not isinstance(message, dict):
        return _stringify_content(message)

    parts: list[str] = []
    reasoning = _stringify_content(
        message.get("reasoning_content")
        or message.get("reasoning")
        or message.get("reasoning_details")
        or message.get("thinking")
    ).strip()
    content = _stringify_content(message.get("content")).strip()
    tool_calls = _stringify_tool_calls(message.get("tool_calls")).strip()

    if reasoning:
        parts.append(f"[Reasoning]\n{reasoning}")
    if content:
        parts.append(content)
    if tool_calls:
        parts.append(f"[Tool Calls]\n{tool_calls}")

    if message.get("role") == "tool":
        metadata_lines = []
        tool_name = str(message.get("name") or "").strip()
        tool_call_id = str(message.get("tool_call_id") or "").strip()
        if tool_name:
            metadata_lines.append(f"name: {tool_name}")
        if tool_call_id:
            metadata_lines.append(f"tool_call_id: {tool_call_id}")
        if metadata_lines:
            parts.append("[Tool Metadata]\n" + "\n".join(metadata_lines))

    return "\n\n".join(part for part in parts if part).strip()


def _count_text_tokens(text: str, encoder) -> int:
    if encoder is not None:
        return len(encoder.encode(text or ""))
    return len(str(text or "").split())


def _count_tokens(messages: list[dict], encoder) -> int:
    total = 0
    for msg in messages:
        total += _count_text_tokens(_stringify_message(msg), encoder)
    return total


def _build_truncation_notice(state: dict, memory_ablation_mode: str = "none") -> str:
    dropped_windows = int(state.get("dropped_windows", 0))
    if dropped_windows <= 0:
        return ""

    if (memory_ablation_mode or "none").strip().lower() == "no_memory_tool":
        return (
            "To fit the context window, earlier exploration windows were truncated and saved "
            "into Exploration Memory page summaries below."
        )

    return (
        "To fit the context window, earlier exploration windows were truncated and saved "
        "into Exploration Memory pages. Use the `memory` tool to retrieve them when needed."
    )


def _message_label(message: dict, idx: int) -> str:
    content = _stringify_content(message.get("content")).strip()
    role = message.get("role", "unknown")
    if role == "tool":
        return f"Tool Result {idx}"
    if role == "assistant" and _assistant_has_tool_call(message):
        return f"Assistant Tool Call {idx}"
    if role == "user" and content.startswith("<tool_response>"):
        return f"Tool Response {idx}"
    return f"{str(role).title()} {idx}"


def _serialize_window_entries(messages: list[dict]) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for idx, msg in enumerate(messages, start=1):
        content = _stringify_message(msg)
        if not content:
            continue
        entries.append((f"### {_message_label(msg, idx)}", content))
    return entries


def _split_entry_segments(
    header: str,
    content: str,
    max_tokens: int,
    encoder,
) -> list[str]:
    combined = f"{header}\n{content}"
    if _count_text_tokens(combined, encoder) <= max_tokens:
        return [combined]

    if encoder is not None:
        content_tokens = encoder.encode(content)
        if not content_tokens:
            return [combined]

        segments = []
        cursor = 0
        part_idx = 1
        while cursor < len(content_tokens):
            part_header = header if part_idx == 1 else f"{header} (cont. {part_idx})"
            allowed = max(1, max_tokens - _count_text_tokens(f"{part_header}\n", encoder))
            chunk_tokens = content_tokens[cursor : cursor + allowed]
            chunk_text = encoder.decode(chunk_tokens)
            segments.append(f"{part_header}\n{chunk_text}")
            cursor += len(chunk_tokens)
            part_idx += 1
        return segments

    words = str(content or "").split()
    if not words:
        return [combined]

    segments = []
    cursor = 0
    part_idx = 1
    while cursor < len(words):
        part_header = header if part_idx == 1 else f"{header} (cont. {part_idx})"
        allowed = max(1, max_tokens - _count_text_tokens(f"{part_header}\n", encoder))
        chunk_words = words[cursor : cursor + allowed]
        chunk_text = " ".join(chunk_words)
        segments.append(f"{part_header}\n{chunk_text}")
        cursor += len(chunk_words)
        part_idx += 1
    return segments


def _build_message_page_chunks(
    messages: list[dict],
    page_max_tokens: int,
    encoder,
) -> list[_PageChunk]:
    entries = _serialize_window_entries(messages)
    if not entries:
        return []

    chunks: list[_PageChunk] = []
    separator_tokens = _count_text_tokens("\n\n", encoder)
    current_segments: list[str] = []
    current_tokens = 0
    current_entry_count = 0

    for header, content in entries:
        for segment in _split_entry_segments(header, content, page_max_tokens, encoder):
            seg_tokens = _count_text_tokens(segment, encoder)
            join_tokens = separator_tokens if current_segments else 0
            if current_segments and current_tokens + join_tokens + seg_tokens > page_max_tokens:
                raw_content = "\n\n".join(current_segments).strip()
                chunks.append(
                    _PageChunk(
                        raw_content=raw_content,
                        entry_count=current_entry_count,
                        token_count=_count_text_tokens(raw_content, encoder),
                    )
                )
                current_segments = []
                current_tokens = 0
                current_entry_count = 0

            if current_segments:
                current_tokens += separator_tokens
            current_segments.append(segment)
            current_tokens += seg_tokens
            current_entry_count += 1

    if current_segments:
        raw_content = "\n\n".join(current_segments).strip()
        chunks.append(
            _PageChunk(
                raw_content=raw_content,
                entry_count=current_entry_count,
                token_count=_count_text_tokens(raw_content, encoder),
            )
        )

    return chunks


def _merge_page_units(units: list[_PageChunk], encoder) -> _PageChunk:
    raw_parts = [unit.raw_content.strip() for unit in units if unit.raw_content.strip()]
    raw_content = "\n\n".join(raw_parts).strip()
    return _PageChunk(
        raw_content=raw_content,
        entry_count=sum(unit.entry_count for unit in units),
        token_count=_count_text_tokens(raw_content, encoder),
    )


def _build_turn_group_page_chunks(
    groups: list[_TurnGroup],
    page_max_tokens: int,
    encoder,
) -> list[_PageChunk]:
    chunks: list[_PageChunk] = []
    current_units: list[_PageChunk] = []
    current_tokens = 0
    separator_tokens = _count_text_tokens("\n\n", encoder)

    def flush_current() -> None:
        nonlocal current_units
        nonlocal current_tokens
        if not current_units:
            return
        chunks.append(_merge_page_units(current_units, encoder))
        current_units = []
        current_tokens = 0

    for group in groups:
        group_chunks = _build_message_page_chunks(
            group.messages,
            page_max_tokens=page_max_tokens,
            encoder=encoder,
        )
        if not group_chunks:
            continue

        if len(group_chunks) > 1:
            flush_current()
            chunks.extend(group_chunks)
            continue

        group_chunk = group_chunks[0]
        join_tokens = separator_tokens if current_units else 0
        if current_units and current_tokens + join_tokens + group_chunk.token_count > page_max_tokens:
            flush_current()

        if current_units:
            current_tokens += separator_tokens
        current_units.append(group_chunk)
        current_tokens += group_chunk.token_count

    flush_current()
    return chunks


def _group_live_window_messages(messages: list[dict]) -> list[_TurnGroup]:
    groups: list[_TurnGroup] = []
    current_messages: list[dict] = []

    for msg in messages:
        if msg.get("role") == "assistant":
            if current_messages:
                groups.append(_TurnGroup(messages=current_messages))
            current_messages = [msg]
            continue

        if current_messages:
            current_messages.append(msg)
        else:
            current_messages = [msg]

    if current_messages:
        groups.append(_TurnGroup(messages=current_messages))

    return groups


def _render_page_summary(summary: str) -> str:
    text = (summary or "").strip()
    if not text:
        return "- Explored a new direction"
    if "\n" not in text:
        return f"- {text}"
    return text


def _build_shared_memory_for_window_pages(
    memory_pages: list[dict],
    max_pages: Optional[int] = None,
) -> str:
    parts = []
    visible_pages = list(memory_pages)
    if max_pages is not None:
        page_limit = max(0, int(max_pages))
        visible_pages = visible_pages[-page_limit:] if page_limit > 0 else []

    for page in visible_pages:
        bullets = [
            (item or "").strip()
            for item in page.get("bullets", [])
            if (item or "").strip()
        ]
        if not bullets:
            continue
        rendered = "\n\n".join(_render_page_summary(item) for item in bullets)
        parts.append(f"Page {page['page_num']}:\n{rendered}")
    return "\n\n".join(parts)


def _append_window_page(
    state: dict,
    raw_window: str,
    summary: str,
    token_count: int,
    entry_count: int,
) -> int:
    pages = state["memory_pages"]
    page_num = len(pages) + 1
    pages.append(
        {
            "page_num": page_num,
            "bullets": [(summary or "").strip() or "Explored a new direction"],
            "raw_content": raw_window.strip() or "[Empty window]",
            "token_count": int(token_count),
            "entry_count": int(entry_count),
        }
    )
    return page_num


class _SharedMemoryTurnManagerV2Mixin:
    """Inject memory into the first user message and flush whole windows on overflow."""

    def __init__(
        self,
        shared_state: dict,
        context_management_tokens: int,
        page_max_tokens: int,
        memory_prompt_max_pages: Optional[int],
        memory_agent,
        memory_ablation_mode: str = "none",
    ):
        self._shared_state = shared_state
        self._context_management_tokens = max(0, int(context_management_tokens))
        self._page_max_tokens = max(256, int(page_max_tokens))
        self._memory_prompt_max_pages = (
            None
            if memory_prompt_max_pages is None
            else max(0, int(memory_prompt_max_pages))
        )
        self._memory_agent = memory_agent
        self._memory_ablation_mode = (
            memory_ablation_mode or "none"
        ).strip().lower()
        self._enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
        self._original_user_content: Optional[str] = None

    def reset(self) -> None:
        self._original_user_content = None
        self._shared_state["dropped_windows"] = 0
        self._shared_state["truncation_notice"] = ""

    def sync_first_user_message(self, messages: list[dict]) -> None:
        user_idx = self._find_first_user_idx(messages)
        if user_idx is None:
            return

        if self._original_user_content is None:
            self._original_user_content = _stringify_content(messages[user_idx].get("content"))

        if self._shared_state.get("dropped_windows", 0) > 0:
            self._shared_state["truncation_notice"] = _build_truncation_notice(
                self._shared_state,
                self._memory_ablation_mode,
            )
        else:
            self._shared_state["truncation_notice"] = ""

        content = self._original_user_content or ""
        notice = self._shared_state.get("truncation_notice", "")
        if notice:
            content += f"\n\n{TRUNCATION_NOTICE_TAG}\n{notice}"

        shared_memory = self._shared_state.get("shared_memory", "")
        if shared_memory:
            marker = (
                MEMORY_SUMMARY_ONLY_SECTION_MARKER
                if self._memory_ablation_mode == "no_memory_tool"
                else MEMORY_SECTION_MARKER
            )
            content += marker + shared_memory

        messages[user_idx]["content"] = content

    def process(self, messages: list[dict], state) -> list[dict]:
        if not messages:
            return messages

        self.sync_first_user_message(messages)
        if self._shared_state.pop("defer_context_flush_once", False):
            print(
                "[ContextMgmt] Deferring one soft context flush so the reasoning "
                "model can consume the full memory ablation response first."
            )
            return messages
        if self._context_management_tokens <= 0:
            return messages

        if _count_tokens(messages, self._enc) <= self._context_management_tokens:
            return messages

        protected = self._keep_only_system_and_first_user(messages)
        window_messages = self._extract_live_window_messages(messages)

        if window_messages:
            page_nums = self._flush_live_window_to_memory(window_messages)
            self._shared_state["dropped_windows"] = (
                int(self._shared_state.get("dropped_windows", 0)) + 1
            )
            page_desc = ", ".join(str(page_num) for page_num in page_nums) if page_nums else "none"
            print(
                "[ContextMgmt] Context management threshold reached; flushed the current live window "
                f"({len(window_messages)} messages) to memory pages [{page_desc}] and "
                "cleared live context."
            )
        else:
            print(
                "[ContextMgmt] Warning: context management threshold reached but there were no buffered "
                "window messages to flush; clearing live context anyway."
            )

        self.sync_first_user_message(protected)

        if _count_tokens(protected, self._enc) > self._context_management_tokens:
            print(
                "[ContextMgmt] Warning: input still exceeds the token budget "
                "after flushing buffered history and clearing live context."
            )

        return protected

    @staticmethod
    def _find_first_user_idx(messages: list[dict]) -> Optional[int]:
        for i, msg in enumerate(messages):
            if msg.get("role") == "user":
                return i
        return None

    def _keep_only_system_and_first_user(self, messages: list[dict]) -> list[dict]:
        user_idx = self._find_first_user_idx(messages)
        if user_idx is None:
            return list(messages)
        return list(messages[: user_idx + 1])

    def _extract_live_window_messages(self, messages: list[dict]) -> list[dict]:
        user_idx = self._find_first_user_idx(messages)
        if user_idx is None:
            return []
        return list(messages[user_idx + 1 :])

    def _flush_live_window_to_memory(self, window_messages: list[dict]) -> list[int]:
        self._shared_state["round"] = int(self._shared_state.get("round", 0)) + 1
        flush_id = int(self._shared_state.get("round", 0))
        turn_groups = _group_live_window_messages(window_messages)
        page_chunks = _build_turn_group_page_chunks(
            turn_groups,
            page_max_tokens=self._page_max_tokens,
            encoder=self._enc,
        )
        if not page_chunks:
            return []

        page_nums: list[int] = []
        for chunk_idx, chunk in enumerate(page_chunks, start=1):
            raw_window = (
                f"### Window {flush_id} / Chunk {chunk_idx}\n"
                f"{chunk.raw_content.strip() or '[Empty chunk]'}"
            )
            summary = self._memory_agent.summarize_window(
                raw_window,
                question=self._original_user_content or "",
            )
            page_num = _append_window_page(
                state=self._shared_state,
                raw_window=raw_window,
                summary=summary,
                token_count=_count_text_tokens(raw_window, self._enc),
                entry_count=chunk.entry_count,
            )
            page_nums.append(page_num)
        self._shared_state["shared_memory"] = _build_shared_memory_for_window_pages(
            self._shared_state.get("memory_pages", []),
            max_pages=self._memory_prompt_max_pages,
        )
        return page_nums


def run_react_agent(
    question: str,
    answer: str = "",
    config=None,
    corpus_searcher: Optional[CorpusSearcher] = None,
    memory_agent=None,
    item_id: str = "",
    language: Optional[str] = None,
    log_dir: Optional[str] = None,
    log_name: str = "trajectory",
    agent_family: Optional[str] = None,
) -> Dict:
    """Run a Gizmo ReAct agent with overflow-triggered page-based memory."""
    if corpus_searcher is None:
        raise ValueError(
            "corpus_searcher (a LocalSearchTool or SearchTool instance) is required "
            "for this pipeline."
        )

    resolved_family = normalize_agent_family(
        agent_family or getattr(config, "agent_family", "qwen")
    )

    from Gizmo.agents.base_agent import ContextManager, LLMConfig
    from Gizmo.agents.deepseek_agent import DeepSeekAgent
    from Gizmo.agents.glm_agent import GLMAgent
    from Gizmo.agents.kimi_agent import KimiAgent
    from Gizmo.agents.qwen_agent import QwenAgent
    from Gizmo.tools.google_scholar_tool import GoogleScholarTool
    from Gizmo.tools.python_tool import PythonTool
    from memory_agent import MemoryAgent
    from memory_tool import MemoryTool

    class SharedMemoryTurnManagerV2(
        _SharedMemoryTurnManagerV2Mixin,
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

    memory_state: dict = {
        "round": 0,
        "shared_memory": "",
        "memory_pages": [],
        "dropped_windows": 0,
        "truncation_notice": "",
        "defer_context_flush_once": False,
    }

    if memory_agent is None:
        memory_model = getattr(config, "memory_model", "") or ""
        memory_base_url = getattr(config, "memory_model_base_url", "") or ""
        memory_api_key = getattr(config, "memory_model_api_key", "EMPTY") or "EMPTY"
        if not memory_model or not memory_base_url:
            raise ValueError(
                "single_agent_react_with_mem_v2.run_react_agent requires either an "
                "explicit memory_agent argument or both config.memory_model and "
                "config.memory_model_base_url."
            )
        memory_agent = MemoryAgent(
            api_base=memory_base_url,
            model_name=memory_model,
            api_key=memory_api_key,
            request_timeout_s=float(getattr(config, "llm_timeout", 120.0)),
        )

    memory_agent.reset_trajectory()
    memory_trajectory_path = None
    if log_dir:
        memory_trajectory_path = os.path.join(log_dir, f"{log_name}_memory_agent.json")
        memory_agent.set_trajectory_autosave(memory_trajectory_path)

    memory_tool = MemoryTool(
        memory_agent=memory_agent,
        memory_pages=memory_state["memory_pages"],
        mode=getattr(config, "memory_ablation_mode", "none"),
        max_pages=getattr(config, "memory_tool_max_pages", 5),
        random_seed=getattr(config, "memory_ablation_random_seed", None),
        memory_state=memory_state,
    )
    use_hle_extra_tools = uses_hle_extra_tools(config)

    context_window_tokens = resolve_context_window_tokens(
        config,
        llm_config.max_tokens,
        default_context_window_tokens=DEFAULT_CONTEXT_WINDOW_TOKENS,
    )
    context_management_tokens = resolve_context_management_tokens(config)
    page_max_tokens = int(
        getattr(config, "page_max_tokens", 0)
        or context_window_tokens
        or DEFAULT_PAGE_MAX_TOKENS
    )

    context_manager = SharedMemoryTurnManagerV2(
        shared_state=memory_state,
        context_management_tokens=context_management_tokens,
        page_max_tokens=page_max_tokens,
        memory_prompt_max_pages=getattr(config, "memory_prompt_max_pages", 10),
        memory_agent=memory_agent,
        memory_ablation_mode=getattr(config, "memory_ablation_mode", "none"),
    )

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
    memory_ablation_mode = (
        getattr(config, "memory_ablation_mode", "none") or "none"
    ).strip().lower()
    if memory_ablation_mode != "no_memory_tool":
        tools.append(memory_tool)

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
            "context_strategy": "mem_v2",
            "agent_family": resolved_family,
            "model": model,
            "base_url": base_url,
            "item_id": item_id,
            "language": language,
        },
    ).attach(agent)
    agent.use(context_manager)
    install_hard_context_window_guard(
        agent,
        context_window_tokens=context_window_tokens,
        encoder=tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None,
        include_native_fields=True,
    )

    aggagent_log_path = ""

    def _save_logs() -> None:
        nonlocal aggagent_log_path
        if not log_dir:
            return
        os.makedirs(log_dir, exist_ok=True)
        try:
            agent.save_trajectory(os.path.join(log_dir, f"{log_name}.json"))
        except Exception as e:
            print(f"[LogSave] Failed to save agent trajectory for {log_name}: {e}")
        if memory_trajectory_path:
            try:
                memory_agent.save_trajectory(memory_trajectory_path)
            except Exception as e:
                print(f"[LogSave] Failed to save memory trajectory for {log_name}: {e}")
        try:
            aggagent_log_path = aggagent_recorder.save(
                aggagent_trajectory_path(log_dir, log_name),
                item_id=item_id,
                extra={
                    "memory_page_count": len(memory_state["memory_pages"]),
                    "shared_memory": memory_state["shared_memory"],
                },
            )
        except Exception as e:
            print(f"[LogSave] Failed to save AggAgent trajectory for {log_name}: {e}")

    try:
        agent.run(initial_user_prompt)
    finally:
        _save_logs()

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

    if log_dir:
        try:
            aggagent_log_path = aggagent_recorder.save(
                aggagent_trajectory_path(log_dir, log_name),
                item_id=item_id,
                prediction=prediction,
                termination=termination,
                total_process_time=total_process_time,
                total_rounds=agent.state.step,
                tool_call_rounds=agent.state.tool_rounds,
                extra={
                    "memory_page_count": len(memory_state["memory_pages"]),
                    "shared_memory": memory_state["shared_memory"],
                },
            )
        except Exception as e:
            print(f"[LogSave] Failed to finalize AggAgent trajectory for {log_name}: {e}")

    print(
        f"[Stats] Agent: {agent_cls.__name__}, "
        f"Total rounds: {agent.state.step}, "
        f"Tool call rounds: {agent.state.tool_rounds}, "
        f"Memory pages: {len(memory_state['memory_pages'])}, "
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
        "shared_memory": memory_state["shared_memory"],
        "aggagent_trajectory_path": aggagent_log_path,
    }
