"""
fugue_agent.py - Multi-agent Gizmo ReAct pipeline with overflow-triggered
shared page memory.

Each agent keeps the same per-agent behavior as
single_agent_react_with_memory.py, but all agents working on the same
question share one thread-safe page store. Every agent injects a viewer-
specific shared-memory summary into its first user message, and the `memory`
tool can retrieve pages created by any agent in the team.
"""

from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from dataclasses import dataclass
from typing import Dict, List, Optional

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
    select_multi_system_prompt,
    uses_hle_extra_tools,
)
from multi_agent_config import Configuration
from gizmo_runtime.agents.base_agent import ContextManager, LLMConfig, RunState
from memory_agent import MemoryAgent
from memory_tool import MemoryTool
from single_agent_react_with_memory import (
    DEFAULT_CONTEXT_WINDOW_TOKENS,
    DEFAULT_PAGE_MAX_TOKENS,
    TRUNCATION_NOTICE_TAG,
    _assistant_has_tool_call,
    _build_truncation_notice,
    _build_turn_group_page_chunks,
    _count_text_tokens,
    _count_tokens,
    _group_live_window_messages,
    _stringify_content,
)
from aggagent_trajectory import AggAgentTrajectoryRecorder


MAX_MULTI_AGENTS = 10
DEFAULT_MEMORY_TOOL_MAX_PAGES = 5
DEFAULT_SHARED_MEMORY_MAX_PAGES_PER_AGENT = 5

MEMORY_SECTION_MARKER_MULTI = (
    "\n\n"
    "## Exploration Memory\n"
    "Below is a high-level summary of earlier exploration windows across your whole team, "
    "organized into your section and teammate sections. Earlier live context have been "
    "removed to fit the context window, but these page summaries tell you what has "
    "already been explored.\n"
    "If you need to rely on past exploration content or inspect its details, you must "
    "use the memory tool to confirm it. You may inspect both your own pages and "
    "teammate pages.\n"
)

_TEAM_MEMORY_DESCRIPTION = (
    "Recall and summarize the raw content of relevant past explorations from your memory pages. "
    "Use this tool when: "
    "(1) Earlier conversation turns are no longer available in the current context — "
    "call memory to recover the detailed content from those earlier rounds; "
    "(2) You need information that was already obtained through a previous search, visit, or exploration — "
    "retrieve it from memory instead of repeating the same query; "
    "(3) You want to inspect relevant exploration content produced by your teammates — "
    "the memory tool can also retrieve teammate pages when needed. "
    "First read the bullet-point summaries under each page in the Exploration Memory section, "
    "then choose ONLY the pages whose exploration directions are directly relevant to your current goal. "
)

_FINALIZATION_PROMPT_PREFIXES = (
    "The conversation has reached the configured context window. Provide",
    "You have reached the maximum number of steps.",
    "Time is running out.",
    "You have used the maximum number of tool calls.",
    "The conversation has reached the context length limit.",
)


@dataclass(frozen=True)
class AgentSpec:
    agent_id: int
    agent_name: str
    family: str
    base_url: str
    model: str
    api_key: str


def _serialize_trajectory_step(step) -> dict:
    payload = asdict(step)
    payload["tool_calls"] = [
        {
            "name": tool_call["name"] if isinstance(tool_call, dict) else tool_call.name,
            "args": tool_call["args"] if isinstance(tool_call, dict) else tool_call.args,
            "result": tool_call["result"] if isinstance(tool_call, dict) else tool_call.result,
        }
        for tool_call in payload.get("tool_calls", [])
    ]
    return payload


def _build_agent_trajectory_payload(
    *,
    agent,
    agent_name: str,
    agent_family: str,
    shared_state: "SharedPageMemoryState",
    local_memory_state: dict,
) -> dict:
    shared_memory, shared_pages = shared_state.get_memory_snapshot()
    agent_pages = [
        page
        for page in shared_pages
        if str(page.get("agent_name") or "").strip() == agent_name
    ]
    return {
        "agent_name": agent_name,
        "agent_family": agent_family,
        "model": agent.model,
        "base_url": getattr(agent, "base_url", ""),
        "system_prompt": agent.system_prompt,
        "messages": [
            {"role": "system", "content": agent.system_prompt},
            *agent.messages,
        ],
        "trajectory": [
            _serialize_trajectory_step(step)
            for step in getattr(agent, "trajectory", [])
        ],
        "run_state": {
            "step": getattr(agent.state, "step", 0),
            "tool_rounds": getattr(agent.state, "tool_rounds", 0),
            "elapsed": getattr(agent.state, "elapsed", 0.0),
            "stop_reason": getattr(agent.state, "stop_reason", ""),
        },
        "local_memory_state": dict(local_memory_state),
        "memory_pages": agent_pages,
        "shared_memory_for_agent": shared_state.get_shared_memory_for_agent(agent_name),
        "shared_memory_page_count": len(shared_pages),
        "shared_memory": shared_memory,
    }


def _save_agent_trajectory_payload(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _split_csv_arg(raw_value: str) -> list[str]:
    return [item.strip() for item in str(raw_value or "").split(",") if item.strip()]


def _expand_per_agent_values(
    raw_values: list[str],
    num_agents: int,
    *,
    default_value: str,
    field_name: str,
) -> list[str]:
    values = [item.strip() for item in raw_values if item.strip()]
    if not values:
        values = [str(default_value or "").strip()]

    if len(values) == 1:
        return values * num_agents

    if len(values) != num_agents:
        raise ValueError(
            f"{field_name} must provide either 1 value or exactly {num_agents} values; "
            f"got {len(values)}."
        )

    return values


def parse_agent_specs(config: Configuration) -> List[AgentSpec]:
    """Return per-agent reasoning specs for multi-agent execution."""
    num_agents = int(getattr(config, "num_agents", 1) or 1)
    if num_agents < 1 or num_agents > MAX_MULTI_AGENTS:
        raise ValueError(
            f"num_agents must be between 1 and {MAX_MULTI_AGENTS}, got {num_agents}"
        )

    default_family = normalize_agent_family(getattr(config, "agent_family", "qwen"))
    families = _expand_per_agent_values(
        _split_csv_arg(getattr(config, "agent_families", "")),
        num_agents,
        default_value=default_family,
        field_name="agent_families",
    )
    families = [normalize_agent_family(family) for family in families]

    urls = _expand_per_agent_values(
        _split_csv_arg(getattr(config, "agent_urls", "")),
        num_agents,
        default_value=getattr(config, "reasoning_model_base_url", ""),
        field_name="agent_urls",
    )
    models = _expand_per_agent_values(
        _split_csv_arg(getattr(config, "agent_models", "")),
        num_agents,
        default_value=getattr(config, "reasoning_model", ""),
        field_name="agent_models",
    )
    api_keys = _expand_per_agent_values(
        _split_csv_arg(getattr(config, "agent_api_keys", "")),
        num_agents,
        default_value=getattr(config, "reasoning_model_api_key", "EMPTY") or "EMPTY",
        field_name="agent_api_keys",
    )

    specs: list[AgentSpec] = []
    for agent_id in range(num_agents):
        base_url = urls[agent_id].strip()
        model = models[agent_id].strip()
        if not base_url:
            raise ValueError(
                f"Agent-{agent_id} is missing a reasoning_model_base_url. "
                "Set --reasoning_model_base_url or --agent_urls."
            )
        if not model:
            raise ValueError(
                f"Agent-{agent_id} is missing a reasoning_model. "
                "Set --reasoning_model or --agent_models."
            )

        specs.append(
            AgentSpec(
                agent_id=agent_id,
                agent_name=f"Agent-{agent_id}",
                family=families[agent_id],
                base_url=base_url,
                model=model,
                api_key=api_keys[agent_id].strip() or "EMPTY",
            )
        )

    return specs


def _render_page_summary(summary: str) -> str:
    text = (summary or "").strip()
    if not text:
        return "- Explored a new direction"
    if "\n" not in text:
        return f"- {text}"
    return text


def _render_page_block(page: dict) -> str:
    bullets = [
        (item or "").strip()
        for item in page.get("bullets", [])
        if (item or "").strip()
    ]
    if not bullets:
        return ""
    rendered = "\n\n".join(_render_page_summary(item) for item in bullets)
    return f"Page {page['page_num']}:\n{rendered}"


def _build_shared_memory_for_team_pages(memory_pages: list[dict]) -> str:
    by_agent: dict[str, list[dict]] = {}
    ordered_agents: list[str] = []
    for page in memory_pages:
        agent_name = (page.get("agent_name") or "").strip() or "Unknown Agent"
        if agent_name not in by_agent:
            by_agent[agent_name] = []
            ordered_agents.append(agent_name)
        by_agent[agent_name].append(page)

    parts = []
    for agent_name in ordered_agents:
        rendered_pages = [
            rendered
            for rendered in (_render_page_block(page) for page in by_agent[agent_name])
            if rendered
        ]
        if rendered_pages:
            parts.append(f"## {agent_name} Explorations\n" + "\n\n".join(rendered_pages))
    return "\n\n".join(parts)


def _build_shared_memory_for_viewer(
    memory_pages: list[dict],
    viewer_agent_name: str,
) -> str:
    by_agent: dict[str, list[dict]] = {}
    ordered_agents: list[str] = []
    for page in memory_pages:
        agent_name = (page.get("agent_name") or "").strip() or "Unknown Agent"
        if agent_name not in by_agent:
            by_agent[agent_name] = []
            ordered_agents.append(agent_name)
        by_agent[agent_name].append(page)

    parts = []

    own_pages = by_agent.get(viewer_agent_name, [])
    own_rendered_pages = [
        rendered for rendered in (_render_page_block(page) for page in own_pages) if rendered
    ]
    if own_rendered_pages:
        parts.append("## Your Explorations\n" + "\n\n".join(own_rendered_pages))

    for agent_name in ordered_agents:
        if agent_name == viewer_agent_name:
            continue

        rendered_pages = [
            rendered
            for rendered in (_render_page_block(page) for page in by_agent[agent_name])
            if rendered
        ]
        if not rendered_pages:
            continue

        parts.append(
            f"## Teammate {agent_name} Explorations\n" + "\n\n".join(rendered_pages)
        )

    return "\n\n".join(parts)


class SharedPageMemoryState:
    """Thread-safe shared page memory for one question."""

    def __init__(
        self,
        *,
        max_pages_per_agent: Optional[int] = DEFAULT_SHARED_MEMORY_MAX_PAGES_PER_AGENT,
    ) -> None:
        self._memory_pages: List[Dict] = []
        self._shared_memory: str = ""
        self._max_pages_per_agent = (
            None if max_pages_per_agent is None else max(1, int(max_pages_per_agent))
        )
        self._next_page_num = 1
        self._lock = threading.Lock()

    def get_shared_memory(self) -> str:
        with self._lock:
            return self._shared_memory

    def get_shared_memory_for_agent(self, agent_name: str) -> str:
        with self._lock:
            return _build_shared_memory_for_viewer(
                self._memory_pages,
                agent_name,
            )

    def get_memory_pages_snapshot(self) -> List[Dict]:
        with self._lock:
            return [self._copy_page(page) for page in self._memory_pages]

    def get_memory_snapshot(self) -> tuple[str, List[Dict]]:
        with self._lock:
            return (
                self._shared_memory,
                [self._copy_page(page) for page in self._memory_pages],
            )

    def append_pages(self, page_payloads: List[Dict]) -> List[int]:
        with self._lock:
            page_nums: List[int] = []
            for payload in page_payloads:
                page_num = self._next_page_num
                self._next_page_num += 1
                page = {
                    "page_num": page_num,
                    "bullets": [
                        (payload.get("summary") or "").strip() or "Explored a new direction"
                    ],
                    "raw_content": (payload.get("raw_content") or "").strip()
                    or "[Empty window]",
                    "token_count": int(payload.get("token_count", 0)),
                    "entry_count": int(payload.get("entry_count", 0)),
                    "agent_id": int(payload.get("agent_id", -1)),
                    "agent_name": payload.get("agent_name", ""),
                    "flush_round": int(payload.get("flush_round", 0)),
                    "chunk_index": int(payload.get("chunk_index", 0)),
                }
                self._memory_pages.append(page)
                page_nums.append(page_num)

            dropped_pages = self._prune_pages_locked()
            if dropped_pages:
                dropped_nums = ", ".join(str(page["page_num"]) for page in dropped_pages)
                print(
                    "[SharedMemory] Pruned oldest page(s) "
                    f"[{dropped_nums}] because shared_memory_max_pages_per_agent="
                    f"{self._max_pages_per_agent}."
                )

            self._shared_memory = _build_shared_memory_for_team_pages(self._memory_pages)
            retained_page_nums = {page["page_num"] for page in self._memory_pages}
            return [page_num for page_num in page_nums if page_num in retained_page_nums]

    def _prune_pages_locked(self) -> List[Dict]:
        if self._max_pages_per_agent is None:
            return []

        keep_counts: Dict[object, int] = {}
        drop_indices: set[int] = set()
        for idx in range(len(self._memory_pages) - 1, -1, -1):
            page = self._memory_pages[idx]
            agent_key = self._page_agent_key(page)
            keep_counts[agent_key] = keep_counts.get(agent_key, 0) + 1
            if keep_counts[agent_key] > self._max_pages_per_agent:
                drop_indices.add(idx)

        if not drop_indices:
            return []

        dropped_pages = [
            self._copy_page(page)
            for idx, page in enumerate(self._memory_pages)
            if idx in drop_indices
        ]
        self._memory_pages = [
            page for idx, page in enumerate(self._memory_pages) if idx not in drop_indices
        ]
        return dropped_pages

    @staticmethod
    def _page_agent_key(page: Dict) -> object:
        try:
            agent_id = int(page.get("agent_id", -1))
        except Exception:
            agent_id = -1
        if agent_id >= 0:
            return ("id", agent_id)
        return ("name", str(page.get("agent_name", "")))

    @staticmethod
    def _copy_page(page: Dict) -> Dict:
        copied = dict(page)
        copied["bullets"] = list(page.get("bullets", []))
        return copied


class SharedMemoryTool(MemoryTool):
    """Memory tool that reads from the shared page store."""

    def __init__(
        self,
        memory_agent: MemoryAgent,
        shared_state: SharedPageMemoryState,
        *,
        max_pages: int = DEFAULT_MEMORY_TOOL_MAX_PAGES,
    ):
        super().__init__(memory_agent=memory_agent, memory_pages=[])
        self._shared_state = shared_state
        self._max_pages = max(1, int(max_pages))
        self.description = _TEAM_MEMORY_DESCRIPTION
        self.parameters = copy.deepcopy(self.parameters)
        pages_schema = self.parameters.get("properties", {}).get("pages", {})
        if pages_schema:
            pages_schema["maxItems"] = self._max_pages
            pages_schema["description"] = (
                f"Page numbers to retrieve (max {self._max_pages}). Read the per-page "
                "summaries in Exploration Memory and select only the relevant ones, "
                "including teammate pages when needed."
            )
        goal_schema = self.parameters.get("properties", {}).get("goal", {})
        if goal_schema:
            goal_schema["description"] = (
                "The specific information you want to extract from these pages."
            )

    def execute(self, pages, goal: str) -> str:
        if not pages:
            return "[Memory] Error: 'pages' parameter is required."
        if not goal:
            return "[Memory] Error: 'goal' parameter is required."

        try:
            parsed_pages = self._parse_pages(pages)
        except Exception as e:
            return f"[Memory] Error: invalid 'pages' parameter: {e}"

        if not parsed_pages:
            return "[Memory] Error: no valid page numbers found in 'pages'."

        if len(parsed_pages) > self._max_pages:
            print(
                f"[Memory] Warning: {len(parsed_pages)} pages requested, "
                f"capping to first {self._max_pages}."
            )
            parsed_pages = parsed_pages[: self._max_pages]

        try:
            return self._memory_agent.consult_pages(
                pages=parsed_pages,
                goal=goal,
                memory_pages=self._shared_state.get_memory_pages_snapshot(),
            )
        except Exception as e:
            return f"[Memory] Error: {e}"


class SharedMemoryTurnManager(ContextManager):
    """Inject team shared memory into the first user message and flush on overflow."""

    def __init__(
        self,
        shared_state: SharedPageMemoryState,
        local_state: dict,
        context_management_tokens: int,
        page_max_tokens: int,
        memory_agent: MemoryAgent,
        agent_id: int,
        agent_name: str,
    ):
        self._shared_state = shared_state
        self._local_state = local_state
        self._context_management_tokens = max(0, int(context_management_tokens))
        self._page_max_tokens = max(256, int(page_max_tokens))
        self._memory_agent = memory_agent
        self._agent_id = agent_id
        self._agent_name = agent_name
        self._enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
        self._original_user_content: Optional[str] = None

    def reset(self) -> None:
        self._original_user_content = None
        self._local_state["round"] = 0
        self._local_state["dropped_windows"] = 0
        self._local_state["truncation_notice"] = ""
        self._local_state["shared_memory"] = self._shared_state.get_shared_memory_for_agent(
            self._agent_name
        )

    def sync_first_user_message(self, messages: list[dict]) -> None:
        user_idx = self._find_first_user_idx(messages)
        if user_idx is None:
            return

        if self._original_user_content is None:
            self._original_user_content = _stringify_content(messages[user_idx].get("content"))

        if self._local_state.get("dropped_windows", 0) > 0:
            self._local_state["truncation_notice"] = _build_truncation_notice(self._local_state)
        else:
            self._local_state["truncation_notice"] = ""

        content = self._original_user_content or ""
        notice = self._local_state.get("truncation_notice", "")
        if notice:
            content += f"\n\n{TRUNCATION_NOTICE_TAG}\n{notice}"

        shared_memory = self._shared_state.get_shared_memory_for_agent(self._agent_name)
        self._local_state["shared_memory"] = shared_memory
        if shared_memory:
            content += MEMORY_SECTION_MARKER_MULTI + shared_memory

        messages[user_idx]["content"] = content

    def process(self, messages: list[dict], state: RunState) -> list[dict]:
        if not messages:
            return messages

        self.sync_first_user_message(messages)
        if self._context_management_tokens <= 0:
            return messages

        if _count_tokens(messages, self._enc) <= self._context_management_tokens:
            return messages

        protected = self._keep_only_system_and_first_user(messages)
        window_messages = self._extract_live_window_messages(messages)

        if window_messages:
            page_nums = self._flush_live_window_to_memory(window_messages)
            self._local_state["dropped_windows"] = (
                int(self._local_state.get("dropped_windows", 0)) + 1
            )
            page_desc = ", ".join(str(page_num) for page_num in page_nums) if page_nums else "none"
            print(
                f"[{self._agent_name}] [ContextMgmt] Context management threshold reached; flushed the "
                f"current live window ({len(window_messages)} messages) to shared memory "
                f"pages [{page_desc}] and cleared live context."
            )
        else:
            print(
                f"[{self._agent_name}] [ContextMgmt] Warning: context management threshold reached but "
                "there were no buffered window messages to flush; clearing live context anyway."
            )

        self.sync_first_user_message(protected)

        if _count_tokens(protected, self._enc) > self._context_management_tokens:
            print(
                f"[{self._agent_name}] [ContextMgmt] Warning: input still exceeds the token "
                "budget after flushing buffered history and clearing live context."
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

    def _extract_final_flush_window_messages(
        self,
        messages: list[dict],
        *,
        drop_final_assistant: bool,
    ) -> list[dict]:
        window_messages = self._extract_live_window_messages(messages)
        if not window_messages:
            return []

        flush_messages = list(window_messages)
        if (
            drop_final_assistant
            and flush_messages
            and flush_messages[-1].get("role") == "assistant"
            and not _assistant_has_tool_call(flush_messages[-1])
        ):
            flush_messages = flush_messages[:-1]

        flush_messages = [
            message
            for message in flush_messages
            if not self._is_finalization_prompt(message)
        ]

        return flush_messages

    @staticmethod
    def _is_finalization_prompt(message: dict) -> bool:
        if message.get("role") != "user":
            return False
        content = _stringify_content(message.get("content")).strip()
        return any(
            content.startswith(prefix) for prefix in _FINALIZATION_PROMPT_PREFIXES
        )

    def flush_remaining_live_window_on_finish(
        self,
        messages: list[dict],
        *,
        drop_final_assistant: bool = True,
    ) -> list[int]:
        window_messages = self._extract_final_flush_window_messages(
            messages,
            drop_final_assistant=drop_final_assistant,
        )
        if not window_messages:
            return []

        page_nums = self._flush_live_window_to_memory(
            window_messages,
            window_label_prefix="Final Window",
        )
        page_desc = ", ".join(str(page_num) for page_num in page_nums) if page_nums else "none"
        print(
            f"[{self._agent_name}] [ContextMgmt] Agent finished; flushed remaining "
            f"live window ({len(window_messages)} messages) to shared memory pages "
            f"[{page_desc}]."
        )
        return page_nums

    def _flush_live_window_to_memory(
        self,
        window_messages: list[dict],
        *,
        window_label_prefix: str = "Window",
    ) -> list[int]:
        self._local_state["round"] = int(self._local_state.get("round", 0)) + 1
        flush_id = int(self._local_state.get("round", 0))

        turn_groups = _group_live_window_messages(window_messages)
        page_chunks = _build_turn_group_page_chunks(
            turn_groups,
            page_max_tokens=self._page_max_tokens,
            encoder=self._enc,
        )
        if not page_chunks:
            return []

        page_payloads: List[Dict] = []
        for chunk_idx, chunk in enumerate(page_chunks, start=1):
            raw_window = (
                f"### {window_label_prefix} {flush_id} / Chunk {chunk_idx}\n"
                f"{chunk.raw_content.strip() or '[Empty chunk]'}"
            )
            summary = self._memory_agent.summarize_window(
                raw_window,
                question=self._original_user_content or "",
            )
            page_payloads.append(
                {
                    "summary": summary,
                    "raw_content": raw_window,
                    "token_count": _count_text_tokens(raw_window, self._enc),
                    "entry_count": chunk.entry_count,
                    "agent_id": self._agent_id,
                    "agent_name": self._agent_name,
                    "flush_round": flush_id,
                    "chunk_index": chunk_idx,
                }
            )

        page_nums = self._shared_state.append_pages(page_payloads)
        self._local_state["shared_memory"] = self._shared_state.get_shared_memory_for_agent(
            self._agent_name
        )
        return page_nums


def run_react_agent(
    question: str,
    answer: str = "",
    config=None,
    corpus_searcher: Optional[CorpusSearcher] = None,
    shared_state: Optional[SharedPageMemoryState] = None,
    memory_agent: Optional[MemoryAgent] = None,
    item_id: str = "",
    language: Optional[str] = None,
    agent_id: int = 0,
    agent_name: str = "",
    log_dir: Optional[str] = None,
    log_name: str = "trajectory",
    agent_family: Optional[str] = None,
) -> Dict:
    """Run one Gizmo agent with page-memory overflow against shared pages."""
    if corpus_searcher is None:
        raise ValueError(
            "corpus_searcher (a LocalSearchTool or SearchTool instance) is required "
            "for this pipeline."
        )
    if config is None:
        config = Configuration.from_args()

    resolved_family = normalize_agent_family(
        agent_family or getattr(config, "agent_family", "qwen")
    )

    from gizmo_runtime.agents.deepseek_agent import DeepSeekAgent
    from gizmo_runtime.agents.glm_agent import GLMAgent
    from gizmo_runtime.agents.kimi_agent import KimiAgent
    from gizmo_runtime.agents.qwen_agent import QwenAgent
    from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool
    from gizmo_runtime.tools.python_tool import PythonTool

    if shared_state is None:
        shared_state = SharedPageMemoryState(
            max_pages_per_agent=getattr(
                config,
                "shared_memory_max_pages_per_agent",
                DEFAULT_SHARED_MEMORY_MAX_PAGES_PER_AGENT,
            ),
        )
    if not agent_name:
        agent_name = f"Agent-{agent_id}"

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

    local_memory_state: dict = {
        "round": 0,
        "shared_memory": shared_state.get_shared_memory_for_agent(agent_name),
        "dropped_windows": 0,
        "truncation_notice": "",
    }

    if memory_agent is None:
        memory_model = getattr(config, "memory_model", "") or ""
        memory_base_url = getattr(config, "memory_model_base_url", "") or ""
        memory_api_key = getattr(config, "memory_model_api_key", "EMPTY") or "EMPTY"
        if not memory_model or not memory_base_url:
            raise ValueError(
                "fugue_agent.run_react_agent requires either an explicit "
                "memory_agent argument or both config.memory_model and "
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
    trajectory_path = ""
    aggagent_log_path = ""
    if log_dir:
        memory_trajectory_path = os.path.join(log_dir, f"{log_name}_memory_agent.json")
        memory_agent.set_trajectory_autosave(memory_trajectory_path)
        trajectory_path = os.path.join(log_dir, f"{log_name}.json")
        aggagent_log_name = f"{item_id or log_name}.json"
        aggagent_log_path = os.path.join(
            log_dir,
            "aggagent",
            f"agent{agent_id}",
            aggagent_log_name,
        )
    else:
        memory_agent.set_trajectory_autosave(None)

    memory_tool = SharedMemoryTool(
        memory_agent=memory_agent,
        shared_state=shared_state,
        max_pages=int(
            getattr(config, "memory_tool_max_pages", DEFAULT_MEMORY_TOOL_MAX_PAGES)
            or DEFAULT_MEMORY_TOOL_MAX_PAGES
        ),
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

    context_manager = SharedMemoryTurnManager(
        shared_state=shared_state,
        local_state=local_memory_state,
        context_management_tokens=context_management_tokens,
        page_max_tokens=page_max_tokens,
        memory_agent=memory_agent,
        agent_id=agent_id,
        agent_name=agent_name,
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
    tools.append(memory_tool)

    agent = agent_cls(
        model=model,
        api_key=api_key,
        base_url=base_url,
        system_prompt=select_multi_system_prompt(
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
            "context_strategy": "multi_memory",
            "agent_id": agent_id,
            "agent_name": agent_name,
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
        label=f"{agent_name} HardContextWindow",
    )

    trajectory_payload: dict = {}

    def _save_logs() -> None:
        nonlocal trajectory_payload
        nonlocal aggagent_log_path
        if not log_dir:
            trajectory_payload = _build_agent_trajectory_payload(
                agent=agent,
                agent_name=agent_name,
                agent_family=resolved_family,
                shared_state=shared_state,
                local_memory_state=local_memory_state,
            )
            return
        os.makedirs(log_dir, exist_ok=True)
        trajectory_payload = _build_agent_trajectory_payload(
            agent=agent,
            agent_name=agent_name,
            agent_family=resolved_family,
            shared_state=shared_state,
            local_memory_state=local_memory_state,
        )
        try:
            _save_agent_trajectory_payload(trajectory_path, trajectory_payload)
        except Exception as e:
            print(f"[LogSave] Failed to save agent trajectory for {log_name}: {e}")
        if memory_trajectory_path:
            try:
                memory_agent.save_trajectory(memory_trajectory_path)
            except Exception as e:
                print(f"[LogSave] Failed to save memory trajectory for {log_name}: {e}")
        try:
            aggagent_log_path = aggagent_recorder.save(
                aggagent_log_path,
                item_id=item_id,
                extra={
                    "agent_id": agent_id,
                    "agent_name": agent_name,
                    "shared_memory_page_count": trajectory_payload.get(
                        "shared_memory_page_count",
                        0,
                    ),
                    "shared_memory": trajectory_payload.get("shared_memory", ""),
                },
            )
        except Exception as e:
            print(f"[LogSave] Failed to save AggAgent trajectory for {log_name}: {e}")

    try:
        agent.run(initial_user_prompt)
    finally:
        try:
            has_final_answer = bool(
                agent.trajectory and getattr(agent.trajectory[-1], "final_content", "")
            )
            context_manager.flush_remaining_live_window_on_finish(
                agent.messages,
                drop_final_assistant=has_final_answer,
            )
        except Exception as e:
            print(f"[{agent_name}] [ContextMgmt] Final live-window flush failed: {e}")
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
    _, shared_pages = shared_state.get_memory_snapshot()
    shared_memory = shared_state.get_shared_memory_for_agent(agent_name)
    if not trajectory_payload:
        trajectory_payload = _build_agent_trajectory_payload(
            agent=agent,
            agent_name=agent_name,
            agent_family=resolved_family,
            shared_state=shared_state,
            local_memory_state=local_memory_state,
        )
    if log_dir:
        try:
            aggagent_log_path = aggagent_recorder.save(
                aggagent_log_path,
                item_id=item_id,
                prediction=prediction,
                termination=termination,
                total_process_time=total_process_time,
                total_rounds=agent.state.step,
                tool_call_rounds=agent.state.tool_rounds,
                extra={
                    "agent_id": agent_id,
                    "agent_name": agent_name,
                    "shared_memory_page_count": trajectory_payload.get(
                        "shared_memory_page_count",
                        len(shared_pages),
                    ),
                    "shared_memory": shared_memory,
                },
            )
        except Exception as e:
            print(f"[LogSave] Failed to finalize AggAgent trajectory for {log_name}: {e}")

    print(
        f"[{agent_name}] [Stats] Family: {resolved_family}, "
        f"Total rounds: {agent.state.step}, "
        f"Tool call rounds: {agent.state.tool_rounds}, "
        f"Shared pages: {len(shared_pages)}, "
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
        "shared_memory": shared_memory,
        "memory_trace_path": memory_trajectory_path or "",
        "trajectory_path": trajectory_path,
        "aggagent_trajectory_path": aggagent_log_path,
        "trajectory": trajectory_payload,
        "agent_id": agent_id,
        "agent_name": agent_name,
        "agent_family": resolved_family,
    }


def _agent_thread(
    agent_spec: AgentSpec,
    question: str,
    answer: str,
    config: Configuration,
    corpus_searcher: CorpusSearcher,
    shared_state: SharedPageMemoryState,
    item_id: str = "",
    language: Optional[str] = None,
    log_dir: Optional[str] = None,
    log_name: str = "trajectory",
) -> Dict:
    agent_config = copy.copy(config)
    agent_config.agent_family = agent_spec.family
    agent_config.reasoning_model = agent_spec.model
    agent_config.reasoning_model_base_url = agent_spec.base_url
    agent_config.reasoning_model_api_key = agent_spec.api_key

    print(
        f"[{agent_spec.agent_name}] Starting with family={agent_spec.family}, "
        f"model={agent_spec.model}, url={agent_spec.base_url}"
    )

    try:
        result = run_react_agent(
            question=question,
            answer=answer,
            config=agent_config,
            corpus_searcher=corpus_searcher,
            shared_state=shared_state,
            item_id=item_id,
            language=language,
            agent_id=agent_spec.agent_id,
            agent_name=agent_spec.agent_name,
            log_dir=log_dir,
            log_name=f"{log_name}_agent{agent_spec.agent_id}",
            agent_family=agent_spec.family,
        )
        result["agent_id"] = agent_spec.agent_id
        result["agent_name"] = agent_spec.agent_name
        result["agent_family"] = agent_spec.family
        result["reasoning_model"] = agent_spec.model
        result["reasoning_model_base_url"] = agent_spec.base_url
        return result
    except Exception as e:
        print(f"[{agent_spec.agent_name}] FATAL: {e}")
        import traceback

        traceback.print_exc()
        return {
            "agent_id": agent_spec.agent_id,
            "agent_name": agent_spec.agent_name,
            "agent_family": agent_spec.family,
            "question": question,
            "answer": answer,
            "prediction": "",
            "termination": f"error: {e}",
            "messages": [],
            "token_count": 0,
            "total_process_time": 0.0,
            "total_rounds": 0,
            "tool_call_rounds": 0,
            "shared_memory": shared_state.get_shared_memory_for_agent(agent_spec.agent_name),
            "memory_trace_path": "",
            "trajectory_path": "",
            "aggagent_trajectory_path": "",
            "trajectory": {},
            "reasoning_model": agent_spec.model,
            "reasoning_model_base_url": agent_spec.base_url,
        }


def run_multi_agent(
    question: str,
    answer: str = "",
    config: Optional[Configuration] = None,
    corpus_searcher: Optional[CorpusSearcher] = None,
    item_id: str = "",
    language: Optional[str] = None,
    log_dir: Optional[str] = None,
    log_name: str = "trajectory",
) -> Dict:
    """Run multiple Gizmo agents in parallel on the same question."""
    if config is None:
        config = Configuration.from_args()
    if corpus_searcher is None:
        raise ValueError(
            "corpus_searcher (a LocalSearchTool or SearchTool instance) is required "
            "for this pipeline."
        )

    agent_specs = parse_agent_specs(config)
    shared_state = SharedPageMemoryState(
        max_pages_per_agent=getattr(
            config,
            "shared_memory_max_pages_per_agent",
            DEFAULT_SHARED_MEMORY_MAX_PAGES_PER_AGENT,
        ),
    )
    start_time = time.time()

    agent_results: List[Optional[Dict]] = [None] * len(agent_specs)

    with ThreadPoolExecutor(
        max_workers=len(agent_specs),
        thread_name_prefix="multi-memory",
    ) as executor:
        futures: Dict[concurrent.futures.Future, int] = {}
        for agent_spec in agent_specs:
            future = executor.submit(
                _agent_thread,
                agent_spec=agent_spec,
                question=question,
                answer=answer,
                config=config,
                corpus_searcher=corpus_searcher,
                shared_state=shared_state,
                item_id=item_id,
                language=language,
                log_dir=log_dir,
                log_name=log_name,
            )
            futures[future] = agent_spec.agent_id

        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            try:
                agent_results[idx] = future.result()
            except Exception as e:
                print(f"[Agent-{idx}] FATAL (outer): {e}")
                import traceback

                traceback.print_exc()
                agent_results[idx] = {
                    "agent_id": idx,
                    "agent_name": f"Agent-{idx}",
                    "agent_family": "",
                    "prediction": "",
                    "termination": f"error: {e}",
                    "messages": [],
                    "shared_memory": shared_state.get_shared_memory_for_agent(
                        f"Agent-{idx}"
                    ),
                    "trajectory_path": "",
                    "aggagent_trajectory_path": "",
                    "trajectory": {},
                }

    shared_memory, memory_pages = shared_state.get_memory_snapshot()
    total_process_time = time.time() - start_time

    return {
        "question": question,
        "answer": answer,
        "total_process_time": total_process_time,
        "shared_memory": shared_memory,
        "memory_pages": memory_pages,
        "agent_results": [
            {
                "agent_id": (result or {}).get("agent_id", idx),
                "name": (result or {}).get("agent_name", f"Agent-{idx}"),
                "agent_family": (result or {}).get("agent_family", ""),
                "reasoning_model": (result or {}).get("reasoning_model", ""),
                "reasoning_model_base_url": (result or {}).get(
                    "reasoning_model_base_url", ""
                ),
                "rounds": (result or {}).get("total_rounds", 0),
                "prediction": (result or {}).get("prediction", ""),
                "termination": (result or {}).get("termination", "no result"),
                "token_count": (result or {}).get("token_count", 0),
                "messages": (result or {}).get("messages", []),
                "tool_call_rounds": (result or {}).get("tool_call_rounds", 0),
                "memory_trace_path": (result or {}).get("memory_trace_path", ""),
                "trajectory_path": (result or {}).get("trajectory_path", ""),
                "aggagent_trajectory_path": (result or {}).get(
                    "aggagent_trajectory_path",
                    "",
                ),
                "trajectory": (result or {}).get("trajectory", {}),
                "shared_memory": (result or {}).get("shared_memory", ""),
            }
            for idx, result in enumerate(agent_results)
        ],
    }
