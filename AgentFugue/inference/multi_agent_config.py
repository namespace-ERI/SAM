from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import Any, Optional


DEFAULT_VISIT_MAX_CONTENT_TOKENS = 95_000
DEFAULT_SNIPPET_MAX_TOKENS = 2048
DEFAULT_CORPUS_SEARCH_TOP_K = 5
DEFAULT_MAX_LLM_CALLS = 150
DEFAULT_META_MAX_LLM_CALLS = 8
DEFAULT_QUESTION_WORKERS = 4
DEFAULT_CONTEXT_WINDOW_TOKENS = 64 * 1024
DEFAULT_CONTEXT_MANAGEMENT_TOKENS = DEFAULT_CONTEXT_WINDOW_TOKENS
DEFAULT_PAGE_MAX_TOKENS = 128 * 1024
DEFAULT_KEEP_RECENT_TURNS = 10
DEFAULT_MAX_TOKENS = 64 * 1024
DEFAULT_MAX_TIME_SECONDS = 150 * 60
DEFAULT_ENABLE_THINKING = True
DEFAULT_LLM_TIMEOUT = 120.0
DEFAULT_LLM_STREAM: Optional[bool] = None
DEFAULT_JINA_TIMEOUT = 180.0
DEFAULT_NUM_SUBAGENTS = 3
DEFAULT_MEMORY_TOOL_MAX_PAGES = 5
DEFAULT_SHARED_MEMORY_MAX_PAGES_PER_AGENT = 5
DEFAULT_SUBAGENT_REPORT_MAX_TOKENS = 8192
SUPPORTED_MULTI_AGENT_SETTINGS = {
    "naive_multi_agent",
    "swarm_multi_agent",
    "fugue_agent",
}


def _parse_optional_int(value: str) -> Optional[int]:
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    try:
        parsed = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected an integer or 'None', got {value!r}"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer or 'None', got {value!r}"
        )
    return parsed


def _env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def _env_optional_int(name: str, default: Optional[int]) -> Optional[int]:
    value = os.environ.get(name)
    if value is None:
        return default
    return _parse_optional_int(value)


def _count_csv_values(value: str) -> int:
    items = [item.strip() for item in str(value or "").split(",") if item.strip()]
    return len(items)


class ConfigParser:
    def __init__(self) -> None:
        parser = argparse.ArgumentParser(
            description=(
                "Run a Gizmo-based multi-agent baseline. Supported settings: "
                "naive_multi_agent, swarm_multi_agent, and fugue_agent."
            )
        )
        parser.add_argument(
            "--multi_agent_setting",
            type=str,
            default=_env_str("MULTI_AGENT_SETTING", "naive_multi_agent"),
            choices=sorted(SUPPORTED_MULTI_AGENT_SETTINGS),
            help="Multi-agent orchestration setting to run.",
        )

        parser.add_argument(
            "--agent_family",
            type=str,
            default=_env_str("AGENT_FAMILY", "qwen"),
            help="Default agent backend family: qwen, glm, kimi, or deepseek.",
        )
        parser.add_argument(
            "--reasoning_model",
            type=str,
            default=_env_str("REASONING_MODEL", ""),
        )
        parser.add_argument(
            "--reasoning_model_api_key",
            type=str,
            default=_env_str("REASONING_MODEL_API_KEY", "EMPTY"),
        )
        parser.add_argument(
            "--reasoning_model_base_url",
            type=str,
            default=_env_str("REASONING_MODEL_BASE_URL", "http://localhost:8001/v1"),
        )
        parser.add_argument("--auxiliary_model", type=str, default=_env_str("AUXILIARY_MODEL", ""))
        parser.add_argument(
            "--auxiliary_model_base_url",
            type=str,
            default=_env_str("AUXILIARY_MODEL_BASE_URL", "http://localhost:8002/v1"),
        )
        parser.add_argument(
            "--auxiliary_model_api_key",
            type=str,
            default=_env_str("AUXILIARY_MODEL_API_KEY", "EMPTY"),
        )

        parser.add_argument(
            "--search_api_key",
            "--serper_api_key",
            dest="search_api_key",
            type=str,
            default=_env_str("SEARCH_API_KEY", _env_str("SERPER_API_KEY", "")),
            help="Serper API key for the online SearchTool.",
        )
        parser.add_argument(
            "--scholar_api_key",
            type=str,
            default=_env_str(
                "SCHOLAR_API_KEY",
                _env_str("SERPER_API_KEY", _env_str("SERPER_KEY_ID", "")),
            ),
            help="Serper API key for the HLE GoogleScholarTool.",
        )
        parser.add_argument(
            "--jina_api_key",
            type=str,
            default=_env_str("JINA_API_KEY", ""),
            help="Jina Reader API key for the online VisitTool.",
        )
        parser.add_argument(
            "--jina_timeout",
            type=float,
            default=_env_float("JINA_TIMEOUT", DEFAULT_JINA_TIMEOUT),
        )
        parser.add_argument(
            "--visit_max_content_tokens",
            type=int,
            default=_env_int("VISIT_MAX_CONTENT_TOKENS", DEFAULT_VISIT_MAX_CONTENT_TOKENS),
        )
        parser.add_argument(
            "--reasoning_output_max_tokens",
            type=_parse_optional_int,
            default=_env_optional_int("REASONING_OUTPUT_MAX_TOKENS", None),
            help="Default output-token reserve for reasoning LLMs.",
        )
        parser.add_argument(
            "--reasoning_effort",
            type=str,
            default=_env_str("REASONING_EFFORT", "high"),
        )

        parser.add_argument(
            "--corpus_index_path",
            type=str,
            default=_env_str("CORPUS_INDEX_PATH", ""),
        )
        parser.add_argument(
            "--corpus_data_path",
            type=str,
            default=_env_str("CORPUS_DATA_PATH", ""),
        )
        parser.add_argument(
            "--embed_api_url",
            type=str,
            default=_env_str("EMBED_API_URL", "http://localhost:8002/v1"),
        )
        parser.add_argument(
            "--embed_model",
            type=str,
            default=_env_str("EMBED_MODEL", "Qwen3-Embedding-8B"),
        )
        parser.add_argument(
            "--embed_api_key",
            type=str,
            default=_env_str("EMBED_API_KEY", "EMPTY"),
        )
        parser.add_argument(
            "--snippet_max_tokens",
            type=int,
            default=_env_int("SNIPPET_MAX_TOKENS", DEFAULT_SNIPPET_MAX_TOKENS),
        )
        parser.add_argument(
            "--corpus_search_top_k",
            type=int,
            default=_env_int("CORPUS_SEARCH_TOP_K", DEFAULT_CORPUS_SEARCH_TOP_K),
        )

        parser.add_argument(
            "--max_llm_call_per_run",
            type=int,
            default=_env_int("MAX_LLM_CALL_PER_RUN", DEFAULT_MAX_LLM_CALLS),
            help="Compatibility default used when role-specific limits are omitted.",
        )
        parser.add_argument(
            "--question_workers",
            type=int,
            default=_env_int("QUESTION_WORKERS", DEFAULT_QUESTION_WORKERS),
        )
        parser.add_argument(
            "--context_window_tokens",
            type=int,
            default=_env_int("CONTEXT_WINDOW_TOKENS", DEFAULT_CONTEXT_WINDOW_TOKENS),
            help="Compatibility default used when role-specific windows are omitted.",
        )
        parser.add_argument(
            "--context_management_tokens",
            type=int,
            default=_env_int("CONTEXT_MANAGEMENT_TOKENS", DEFAULT_CONTEXT_MANAGEMENT_TOKENS),
            help=(
                "Soft token budget for fugue_agent memory management. Other "
                "baselines accept it for SAM-script compatibility."
            ),
        )
        parser.add_argument(
            "--page_max_tokens",
            type=int,
            default=_env_int("PAGE_MAX_TOKENS", DEFAULT_PAGE_MAX_TOKENS),
            help="Maximum token budget for each fugue_agent memory page.",
        )
        parser.add_argument(
            "--memory_tool_max_pages",
            type=int,
            default=_env_int("MEMORY_TOOL_MAX_PAGES", DEFAULT_MEMORY_TOOL_MAX_PAGES),
            help="Maximum number of shared-memory pages one memory tool call may retrieve.",
        )
        parser.add_argument(
            "--shared_memory_max_pages_per_agent",
            type=_parse_optional_int,
            default=_env_optional_int(
                "SHARED_MEMORY_MAX_PAGES_PER_AGENT",
                DEFAULT_SHARED_MEMORY_MAX_PAGES_PER_AGENT,
            ),
            help=(
                "Maximum number of pages each fugue_agent may keep in shared memory. "
                "Oldest pages from that agent are discarded when the limit is exceeded. "
                "Use 'None' to disable page cleanup."
            ),
        )
        parser.add_argument(
            "--keep_recent_turns",
            type=int,
            default=_env_int("KEEP_RECENT_TURNS", DEFAULT_KEEP_RECENT_TURNS),
            help="Accepted for compatibility; unused because these baselines have no truncating manager.",
        )
        parser.add_argument(
            "--eval_task",
            "--dataset",
            dest="eval_task",
            type=str,
            default=_env_str("EVAL_TASK", _env_str("DATASET", "bcp")),
        )
        parser.add_argument(
            "--resume",
            dest="resume",
            action="store_true",
            default=True,
        )
        parser.add_argument(
            "--no_resume",
            dest="resume",
            action="store_false",
        )
        parser.add_argument("--eval_data_path", type=str, default=_env_str("EVAL_DATA_PATH", ""))
        parser.add_argument("--results_dir", type=str, default=_env_str("RESULTS_DIR", ""))
        parser.add_argument("--logs_base_dir", type=str, default=_env_str("LOGS_BASE_DIR", ""))
        parser.add_argument(
            "--version",
            type=str,
            default=_env_str("VERSION", "agentfugue_default"),
        )

        parser.add_argument("--memory_model", type=str, default=_env_str("MEMORY_MODEL", ""))
        parser.add_argument(
            "--memory_model_base_url",
            type=str,
            default=_env_str("MEMORY_MODEL_BASE_URL", ""),
        )
        parser.add_argument(
            "--memory_model_api_key",
            type=str,
            default=_env_str("MEMORY_MODEL_API_KEY", "EMPTY"),
        )
        parser.add_argument(
            "--num_agents",
            type=int,
            default=_env_int("NUM_AGENTS", 0),
            help=(
                "Number of concurrent agents for fugue_agent. Defaults to "
                "--num_subagents when omitted."
            ),
        )
        parser.add_argument(
            "--agent_families",
            type=str,
            default=_env_str("AGENT_FAMILIES", ""),
            help="Comma-separated agent families for fugue_agent.",
        )
        parser.add_argument(
            "--agent_urls",
            type=str,
            default=_env_str("AGENT_URLS", ""),
            help="Comma-separated reasoning-model base URLs for fugue_agent.",
        )
        parser.add_argument(
            "--agent_models",
            type=str,
            default=_env_str("AGENT_MODELS", ""),
            help="Comma-separated reasoning-model names for fugue_agent.",
        )
        parser.add_argument(
            "--agent_api_keys",
            type=str,
            default=_env_str("AGENT_API_KEYS", ""),
            help="Comma-separated reasoning-model API keys for fugue_agent.",
        )

        stream_group = parser.add_mutually_exclusive_group()
        stream_group.add_argument(
            "--llm_stream",
            dest="llm_stream",
            action="store_true",
            default=DEFAULT_LLM_STREAM,
        )
        stream_group.add_argument(
            "--no_llm_stream",
            dest="llm_stream",
            action="store_false",
        )

        thinking_group = parser.add_mutually_exclusive_group()
        thinking_group.add_argument(
            "--enable_thinking",
            dest="enable_thinking",
            action="store_true",
            default=DEFAULT_ENABLE_THINKING,
        )
        thinking_group.add_argument(
            "--disable_thinking",
            dest="enable_thinking",
            action="store_false",
        )

        parser.add_argument(
            "--llm_timeout",
            type=float,
            default=_env_float("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT),
        )
        parser.add_argument(
            "--max_time_seconds",
            type=int,
            default=_env_int("MAX_TIME_SECONDS", DEFAULT_MAX_TIME_SECONDS),
        )
        parser.add_argument("--max_tokens", type=int, default=_env_int("MAX_TOKENS", DEFAULT_MAX_TOKENS))

        parser.add_argument(
            "--num_subagents",
            type=int,
            default=_env_int("NUM_SUBAGENTS", DEFAULT_NUM_SUBAGENTS),
            help="Number of parallel search agents. The baseline default is 3.",
        )
        parser.add_argument(
            "--subagent_workers",
            type=int,
            default=_env_int("SUBAGENT_WORKERS", DEFAULT_NUM_SUBAGENTS),
            help="Parallel workers inside one question for subagent execution.",
        )
        parser.add_argument(
            "--subagent_report_max_tokens",
            type=int,
            default=_env_int("SUBAGENT_REPORT_MAX_TOKENS", DEFAULT_SUBAGENT_REPORT_MAX_TOKENS),
            help="Approximate token cap for each subagent report passed to the meta-agent.",
        )

        parser.add_argument("--meta_agent_family", type=str, default=_env_str("META_AGENT_FAMILY", ""))
        parser.add_argument("--meta_reasoning_model", type=str, default=_env_str("META_REASONING_MODEL", ""))
        parser.add_argument(
            "--meta_reasoning_model_base_url",
            type=str,
            default=_env_str("META_REASONING_MODEL_BASE_URL", ""),
        )
        parser.add_argument(
            "--meta_reasoning_model_api_key",
            type=str,
            default=_env_str("META_REASONING_MODEL_API_KEY", ""),
        )
        parser.add_argument(
            "--meta_max_llm_call_per_run",
            type=int,
            default=_env_int("META_MAX_LLM_CALL_PER_RUN", DEFAULT_META_MAX_LLM_CALLS),
        )
        parser.add_argument(
            "--meta_context_window_tokens",
            type=int,
            default=_env_int("META_CONTEXT_WINDOW_TOKENS", 0),
            help="Hard context window for meta-agent. Defaults to --context_window_tokens.",
        )
        parser.add_argument(
            "--meta_reasoning_output_max_tokens",
            type=_parse_optional_int,
            default=_env_optional_int("META_REASONING_OUTPUT_MAX_TOKENS", None),
        )

        parser.add_argument("--sub_agent_family", type=str, default=_env_str("SUB_AGENT_FAMILY", ""))
        parser.add_argument("--sub_reasoning_model", type=str, default=_env_str("SUB_REASONING_MODEL", ""))
        parser.add_argument(
            "--sub_reasoning_model_base_url",
            type=str,
            default=_env_str("SUB_REASONING_MODEL_BASE_URL", ""),
        )
        parser.add_argument(
            "--sub_reasoning_model_api_key",
            type=str,
            default=_env_str("SUB_REASONING_MODEL_API_KEY", ""),
        )
        parser.add_argument(
            "--sub_max_llm_call_per_run",
            type=int,
            default=_env_int("SUB_MAX_LLM_CALL_PER_RUN", 0),
            help="Hard max LLM rounds for each subagent. Defaults to --max_llm_call_per_run.",
        )
        parser.add_argument(
            "--sub_context_window_tokens",
            type=int,
            default=_env_int("SUB_CONTEXT_WINDOW_TOKENS", 0),
            help="Hard context window for each subagent. Defaults to --context_window_tokens.",
        )
        parser.add_argument(
            "--sub_reasoning_output_max_tokens",
            type=_parse_optional_int,
            default=_env_optional_int("SUB_REASONING_OUTPUT_MAX_TOKENS", None),
        )

        self.args = parser.parse_args()


@dataclass
class Configuration:
    multi_agent_setting: str = "naive_multi_agent"

    agent_family: str = "qwen"
    reasoning_model: str = ""
    reasoning_model_api_key: str = "EMPTY"
    reasoning_model_base_url: str = "http://localhost:8001/v1"
    auxiliary_model: str = ""
    auxiliary_model_base_url: str = "http://localhost:8002/v1"
    auxiliary_model_api_key: str = "EMPTY"

    search_api_key: str = ""
    scholar_api_key: str = ""
    jina_api_key: str = ""
    jina_timeout: float = DEFAULT_JINA_TIMEOUT
    visit_max_content_tokens: int = DEFAULT_VISIT_MAX_CONTENT_TOKENS
    reasoning_output_max_tokens: Optional[int] = None
    reasoning_effort: str = "high"

    corpus_index_path: str = ""
    corpus_data_path: str = ""
    embed_api_url: str = "http://localhost:8002/v1"
    embed_model: str = "Qwen3-Embedding-8B"
    embed_api_key: str = "EMPTY"
    snippet_max_tokens: int = DEFAULT_SNIPPET_MAX_TOKENS
    corpus_search_top_k: int = DEFAULT_CORPUS_SEARCH_TOP_K

    max_llm_call_per_run: int = DEFAULT_MAX_LLM_CALLS
    question_workers: int = DEFAULT_QUESTION_WORKERS
    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    context_management_tokens: int = DEFAULT_CONTEXT_MANAGEMENT_TOKENS
    page_max_tokens: int = DEFAULT_PAGE_MAX_TOKENS
    memory_tool_max_pages: int = DEFAULT_MEMORY_TOOL_MAX_PAGES
    shared_memory_max_pages_per_agent: Optional[int] = (
        DEFAULT_SHARED_MEMORY_MAX_PAGES_PER_AGENT
    )
    keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS
    eval_task: str = "bcp"
    resume: bool = True
    eval_data_path: str = ""
    results_dir: str = ""
    logs_base_dir: str = ""
    version: str = "agentfugue_default"

    memory_model: str = ""
    memory_model_base_url: str = ""
    memory_model_api_key: str = "EMPTY"
    num_agents: int = 0
    agent_families: str = ""
    agent_urls: str = ""
    agent_models: str = ""
    agent_api_keys: str = ""

    llm_generate_cfg: dict[str, Any] = field(
        default_factory=lambda: {
            "temperature": 1.0,
            "top_p": 0.95,
            "presence_penalty": 1.5,
        }
    )
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_time_seconds: int = DEFAULT_MAX_TIME_SECONDS
    enable_thinking: bool = DEFAULT_ENABLE_THINKING
    llm_timeout: float = DEFAULT_LLM_TIMEOUT
    llm_stream: Optional[bool] = DEFAULT_LLM_STREAM

    num_subagents: int = DEFAULT_NUM_SUBAGENTS
    subagent_workers: int = DEFAULT_NUM_SUBAGENTS
    subagent_report_max_tokens: int = DEFAULT_SUBAGENT_REPORT_MAX_TOKENS

    meta_agent_family: str = ""
    meta_reasoning_model: str = ""
    meta_reasoning_model_base_url: str = ""
    meta_reasoning_model_api_key: str = ""
    meta_max_llm_call_per_run: int = DEFAULT_META_MAX_LLM_CALLS
    meta_context_window_tokens: int = 0
    meta_reasoning_output_max_tokens: Optional[int] = None

    sub_agent_family: str = ""
    sub_reasoning_model: str = ""
    sub_reasoning_model_base_url: str = ""
    sub_reasoning_model_api_key: str = ""
    sub_max_llm_call_per_run: int = 0
    sub_context_window_tokens: int = 0
    sub_reasoning_output_max_tokens: Optional[int] = None

    @classmethod
    def from_args(cls) -> "Configuration":
        parser = ConfigParser()
        values = vars(parser.args)
        setting = str(values.get("multi_agent_setting") or "naive_multi_agent").strip()
        if setting not in SUPPORTED_MULTI_AGENT_SETTINGS:
            supported = ", ".join(sorted(SUPPORTED_MULTI_AGENT_SETTINGS))
            raise ValueError(f"Unsupported multi_agent_setting {setting!r}; expected one of: {supported}")
        if setting == "swarm_multi_agent" and values.get("version") == "agentfugue_default":
            values["version"] = "agentfugue_swarm"
        if setting == "fugue_agent" and values.get("version") == "agentfugue_default":
            values["version"] = "agentfugue_memory"
        num_subagents = int(values.get("num_subagents") or DEFAULT_NUM_SUBAGENTS)
        if setting != "fugue_agent" and (num_subagents < 1 or num_subagents > 3):
            raise ValueError("num_subagents must be between 1 and 3.")
        num_agents = int(values.get("num_agents") or 0)
        if setting == "fugue_agent":
            if num_agents <= 0:
                num_agents = _count_csv_values(values.get("agent_families", "")) or num_subagents
            if num_agents < 1 or num_agents > 10:
                raise ValueError("num_agents must be between 1 and 10 for fugue_agent.")
            values["num_agents"] = num_agents
        else:
            values["num_agents"] = num_agents or num_subagents
        return cls(**values)
