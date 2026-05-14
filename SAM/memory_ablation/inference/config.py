import os
from typing import Any, Dict, Optional

import argparse

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - lightweight CLI/help fallback
    class BaseModel:
        model_fields: dict[str, object] = {}

        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            annotations = getattr(cls, "__annotations__", {})
            cls.model_fields = {
                name: getattr(cls, name)
                for name in annotations
                if not name.startswith("_")
            }

        def __init__(self, **kwargs):
            for name in self.model_fields:
                value = kwargs[name] if name in kwargs else getattr(self.__class__, name)
                if callable(value):
                    value = value()
                setattr(self, name, value)

    def Field(default=None, default_factory=None, **_kwargs):
        return default_factory if default_factory is not None else default

try:
    from langchain_core.runnables import RunnableConfig
except ImportError:  # pragma: no cover - optional runtime dependency
    RunnableConfig = Dict[str, Any]


DEFAULT_VISIT_MAX_CONTENT_TOKENS = 95_000
DEFAULT_SNIPPET_MAX_TOKENS = 2048
DEFAULT_CORPUS_SEARCH_TOP_K = 5
DEFAULT_MAX_LLM_CALLS = 150
DEFAULT_QUESTION_WORKERS = 4
DEFAULT_CONTEXT_WINDOW_TOKENS = 64 * 1024
DEFAULT_CONTEXT_MANAGEMENT_TOKENS = DEFAULT_CONTEXT_WINDOW_TOKENS
DEFAULT_PAGE_MAX_TOKENS = 128 * 1024
DEFAULT_MEMORY_PROMPT_MAX_PAGES = 10
DEFAULT_KEEP_RECENT_TURNS = 10
DEFAULT_MAX_TOKENS = 64 * 1024
DEFAULT_MAX_TIME_SECONDS = 150 * 60
DEFAULT_ENABLE_THINKING = True
DEFAULT_LLM_TIMEOUT = 120.0
DEFAULT_LLM_STREAM: Optional[bool] = None
DEFAULT_JINA_TIMEOUT = 180.0
DEFAULT_MEMORY_ABLATION_MODE = "none"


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


def _parse_optional_nonnegative_int(value: str) -> Optional[int]:
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    try:
        parsed = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer or 'None', got {value!r}"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer or 'None', got {value!r}"
        )
    return parsed


class ConfigParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument(
            "--agent_family",
            type=str,
            default="qwen",
            help="Agent backend family: qwen, glm, kimi, or deepseek.",
        )
        self.parser.add_argument("--reasoning_model", type=str, default="")
        self.parser.add_argument("--reasoning_model_api_key", type=str, default="EMPTY")
        self.parser.add_argument("--reasoning_model_base_url", type=str, default="http://localhost:8001/v1")
        self.parser.add_argument("--auxiliary_model", type=str, default="")
        self.parser.add_argument("--auxiliary_model_base_url", type=str, default="http://localhost:8002/v1")
        self.parser.add_argument("--auxiliary_model_api_key", type=str, default="EMPTY")
        self.parser.add_argument(
            "--search_api_key",
            "--serper_api_key",
            dest="search_api_key",
            type=str,
            default=os.environ.get("SEARCH_API_KEY", os.environ.get("SERPER_API_KEY", "")),
            help="Serper API key for the online SearchTool.",
        )
        self.parser.add_argument(
            "--scholar_api_key",
            type=str,
            default=os.environ.get(
                "SCHOLAR_API_KEY",
                os.environ.get("SERPER_API_KEY", os.environ.get("SERPER_KEY_ID", "")),
            ),
            help=(
                "Serper API key for the GoogleScholarTool. "
                "Defaults to SCHOLAR_API_KEY, SERPER_API_KEY, then SERPER_KEY_ID."
            ),
        )
        self.parser.add_argument(
            "--jina_api_key",
            type=str,
            default=os.environ.get("JINA_API_KEY", ""),
            help="Jina Reader API key for the online VisitTool.",
        )
        self.parser.add_argument(
            "--jina_timeout",
            type=float,
            default=float(os.environ.get("JINA_TIMEOUT", DEFAULT_JINA_TIMEOUT)),
            help="Read timeout in seconds for online VisitTool Jina Reader requests.",
        )
        self.parser.add_argument(
            "--visit_max_content_tokens",
            type=int,
            default=DEFAULT_VISIT_MAX_CONTENT_TOKENS,
            help="Maximum webpage tokens kept before online VisitTool truncation.",
        )
        self.parser.add_argument(
            "--reasoning_output_max_tokens",
            type=_parse_optional_int,
            default=None,
            help=(
                "Default output-token reserve for the reasoning LLM. "
                "Use 'None' to omit max_tokens and let the backend decide."
            ),
        )
        self.parser.add_argument(
            "--reasoning_effort",
            type=str,
            default="high",
            help=(
                "Optional provider reasoning-effort knob for compatible reasoning "
                "models, such as DeepSeek V4 low/medium/high."
            ),
        )
        self.parser.add_argument("--summary_model", type=str, default="")
        self.parser.add_argument("--summary_model_base_url", type=str, default="")
        self.parser.add_argument("--summary_model_api_key", type=str, default="")
        self.parser.add_argument("--summary_prompt", type=str, default="")
        self.parser.add_argument("--summary_max_tokens", type=int, default=2048)
        self.parser.add_argument("--summary_temperature", type=float, default=0.0)
        self.parser.add_argument("--memory_model", type=str, default="")
        self.parser.add_argument("--memory_model_base_url", type=str, default="")
        self.parser.add_argument("--memory_model_api_key", type=str, default="EMPTY")
        self.parser.add_argument(
            "--num_agents",
            type=int,
            default=1,
            help="Number of concurrent agents per question in multi-agent mode.",
        )
        self.parser.add_argument(
            "--agent_families",
            type=str,
            default="",
            help=(
                "Comma-separated agent families (qwen, glm, kimi, deepseek), one per agent. "
                "Empty means all agents use --agent_family."
            ),
        )
        self.parser.add_argument(
            "--agent_urls",
            type=str,
            default="",
            help="Comma-separated reasoning-model base URLs, one per agent.",
        )
        self.parser.add_argument(
            "--agent_models",
            type=str,
            default="",
            help="Comma-separated reasoning-model names, one per agent.",
        )
        self.parser.add_argument(
            "--agent_api_keys",
            type=str,
            default="",
            help="Comma-separated reasoning-model API keys, one per agent.",
        )
        # Local corpus search (FAISS + remote vllm embedding)
        self.parser.add_argument("--corpus_index_path", type=str, default="",
                                 help="Path to the pre-built FAISS corpus index directory")
        self.parser.add_argument("--corpus_data_path", type=str, default="",
                                 help="Path to the corpus arrow files directory")
        self.parser.add_argument("--embed_api_url", type=str, default="http://localhost:8002/v1",
                                 help="Base URL of the vllm embedding API (e.g. http://localhost:8002/v1)")
        self.parser.add_argument("--embed_model", type=str, default="Qwen3-Embedding-8B",
                                 help="Model name served by the vllm embedding API")
        self.parser.add_argument("--embed_api_key", type=str, default="EMPTY",
                                 help="API key for the vllm embedding server")
        self.parser.add_argument("--snippet_max_tokens", type=int, default=DEFAULT_SNIPPET_MAX_TOKENS,
                                 help="Maximum tokens per search snippet")
        self.parser.add_argument("--corpus_search_top_k", type=int, default=DEFAULT_CORPUS_SEARCH_TOP_K,
                                 help="Number of search results to return per query")
        self.parser.add_argument("--max_llm_call_per_run", type=int, default=DEFAULT_MAX_LLM_CALLS)
        self.parser.add_argument(
            "--llm_timeout",
            type=float,
            default=DEFAULT_LLM_TIMEOUT,
            help="Timeout in seconds for reasoning/auxiliary LLM requests.",
        )
        self.parser.add_argument("--question_workers", type=int, default=DEFAULT_QUESTION_WORKERS,
                                 help="Question-level parallel workers")
        self.parser.add_argument(
            "--context_window_tokens",
            type=int,
            default=DEFAULT_CONTEXT_WINDOW_TOKENS,
            help=(
                "Hard context-window token budget. When reached, the agent forces "
                "one final answer without tool calls."
            ),
        )
        self.parser.add_argument(
            "--context_management_tokens",
            type=int,
            default=DEFAULT_CONTEXT_MANAGEMENT_TOKENS,
            help=(
                "Soft token budget that triggers context management strategies "
                "(sum/discard/recent-k/memory). Set to 0 to disable the context "
                "management strategy."
            ),
        )
        self.parser.add_argument(
            "--page_max_tokens",
            type=int,
            default=DEFAULT_PAGE_MAX_TOKENS,
            help="Maximum token budget for each stored memory page.",
        )
        self.parser.add_argument(
            "--memory_prompt_max_pages",
            type=_parse_optional_nonnegative_int,
            default=DEFAULT_MEMORY_PROMPT_MAX_PAGES,
            help=(
                "Maximum number of latest memory pages shown in the first user "
                "prompt. Use 0 to hide all pages or 'None' to show all memory pages."
            ),
        )
        self.parser.add_argument(
            "--memory_tool_max_pages",
            type=int,
            default=5,
            help="Maximum number of pages one memory tool call may retrieve.",
        )
        self.parser.add_argument(
            "--memory_ablation_mode",
            type=str,
            default=DEFAULT_MEMORY_ABLATION_MODE,
            choices=[
                "none",
                "no_memory_tool",
                "latest_page_summary",
                "random_page_summary",
                "full_content",
            ],
            help=(
                "Page-memory ablation mode. 'none' keeps normal behavior; "
                "'no_memory_tool' hides the memory tool but still injects page "
                "summaries; 'latest_page_summary' ignores requested pages and "
                "summarizes only the latest page; 'random_page_summary' ignores "
                "requested pages and summarizes one random page; 'full_content' "
                "ignores the goal and returns raw selected page content."
            ),
        )
        self.parser.add_argument(
            "--memory_ablation_random_seed",
            type=int,
            default=None,
            help=(
                "Optional random seed for random_page_summary. If omitted, each "
                "run uses the process default randomness."
            ),
        )
        self.parser.add_argument(
            "--shared_memory_max_teammate_pages",
            type=_parse_optional_int,
            default=None,
            help=(
                "Maximum number of latest memory pages shown per teammate in the "
                "shared-memory prompt section. Use 'None' to show all teammate pages."
            ),
        )
        self.parser.add_argument(
            "--keep_recent_turns",
            type=int,
            default=DEFAULT_KEEP_RECENT_TURNS,
            help="When truncating tool responses is not enough, keep only the most recent k turns.",
        )
        self.parser.add_argument(
            "--eval_task",
            "--dataset",
            dest="eval_task",
            type=str,
            default="bcp",
        )
        self.parser.add_argument(
            "--resume",
            dest="resume",
            action="store_true",
            default=True,
            help="Resume from an existing result JSONL when possible (default: enabled).",
        )
        self.parser.add_argument(
            "--no_resume",
            dest="resume",
            action="store_false",
            help="Ignore any existing result JSONL and rerun all items from scratch.",
        )
        self.parser.add_argument(
            "--eval_data_path",
            type=str,
            default="",
            help="Path to the evaluation JSONL file.",
        )
        self.parser.add_argument(
            "--results_dir",
            type=str,
            default="",
            help="Directory for evaluation result JSONL outputs.",
        )
        self.parser.add_argument(
            "--logs_base_dir",
            type=str,
            default="",
            help="Base directory for per-run logs.",
        )
        self.parser.add_argument("--version", type=str, default="default")
        stream_group = self.parser.add_mutually_exclusive_group()
        stream_group.add_argument(
            "--llm_stream",
            dest="llm_stream",
            action="store_true",
            default=None,
            help="Force chat.completions streaming for supported agents.",
        )
        stream_group.add_argument(
            "--no_llm_stream",
            dest="llm_stream",
            action="store_false",
            help="Disable chat.completions streaming even when an agent defaults to it.",
        )
        self.args = self.parser.parse_args()


class Configuration(BaseModel):
    """Configuration for the Gizmo-based ReAct agent pipeline."""

    agent_family: str = Field(default="qwen")

    # Reasoning model (agent backbone + LocalVisitTool extraction)
    reasoning_model: str = Field(default="")
    reasoning_model_api_key: str = Field(default="EMPTY")
    reasoning_model_base_url: str = Field(default="http://localhost:8001/v1")

    # Auxiliary model (optional; not used in current pipeline, kept for compatibility)
    auxiliary_model: str = Field(default="")
    auxiliary_model_base_url: str = Field(default="http://localhost:8002/v1")
    auxiliary_model_api_key: str = Field(default="EMPTY")

    # Online web tools
    search_api_key: str = Field(
        default="",
        description="Serper API key for the online SearchTool.",
    )
    scholar_api_key: str = Field(
        default="",
        description=(
            "Serper API key for the GoogleScholarTool. "
            "Falls back to SCHOLAR_API_KEY, SERPER_API_KEY, then SERPER_KEY_ID via CLI defaults."
        ),
    )
    jina_api_key: str = Field(
        default="",
        description="Jina Reader API key for the online VisitTool.",
    )
    jina_timeout: float = Field(
        default=DEFAULT_JINA_TIMEOUT,
        description="Read timeout in seconds for online VisitTool Jina Reader requests.",
    )
    visit_max_content_tokens: int = Field(
        default=DEFAULT_VISIT_MAX_CONTENT_TOKENS,
        description="Maximum webpage tokens kept before online VisitTool truncation.",
    )
    reasoning_output_max_tokens: Optional[int] = Field(
        default=None,
        description=(
            "Default output-token reserve for the reasoning LLM. "
            "None means the request omits max_tokens and lets the backend decide."
        ),
    )
    reasoning_effort: str = Field(
        default="high",
        description=(
            "Optional provider reasoning-effort knob for compatible reasoning models."
        ),
    )

    # Dedicated summary model used by RollingSummaryContextManager
    summary_model: str = Field(default="")
    summary_model_base_url: str = Field(default="")
    summary_model_api_key: str = Field(default="")
    summary_prompt: str = Field(default="")
    summary_max_tokens: int = Field(default=2048)
    summary_temperature: float = Field(default=0.0)

    # Memory model (optional; falls back to auxiliary/reasoning when omitted)
    memory_model: str = Field(default="")
    memory_model_base_url: str = Field(default="")
    memory_model_api_key: str = Field(default="EMPTY")

    # Multi-agent overrides for the reasoning model endpoint
    num_agents: int = Field(
        default=1,
        description="Number of concurrent agents per question in multi-agent mode.",
    )
    agent_families: str = Field(
        default="",
        description=(
            "Comma-separated agent families (qwen, glm, kimi, deepseek), one per agent. "
            "Empty means all agents use agent_family."
        ),
    )
    agent_urls: str = Field(
        default="",
        description="Comma-separated reasoning-model base URLs, one per agent.",
    )
    agent_models: str = Field(
        default="",
        description="Comma-separated reasoning-model names, one per agent.",
    )
    agent_api_keys: str = Field(
        default="",
        description="Comma-separated reasoning-model API keys, one per agent.",
    )

    # FAISS corpus index
    corpus_index_path: str = Field(
        default="",
        description="Path to the pre-built FAISS corpus index directory.",
    )
    corpus_data_path: str = Field(
        default="",
        description="Path to the corpus arrow files directory.",
    )

    # Remote vllm embedding API (used by LocalSearchTool)
    embed_api_url: str = Field(
        default="http://localhost:8002/v1",
        description="Base URL of the vllm embedding API.",
    )
    embed_model: str = Field(
        default="Qwen3-Embedding-8B",
        description="Model name served by the vllm embedding API.",
    )
    embed_api_key: str = Field(
        default="EMPTY",
        description="API key for the vllm embedding server.",
    )

    snippet_max_tokens: int = Field(default=DEFAULT_SNIPPET_MAX_TOKENS)
    corpus_search_top_k: int = Field(default=DEFAULT_CORPUS_SEARCH_TOP_K)

    max_llm_call_per_run: int = Field(default=DEFAULT_MAX_LLM_CALLS)
    question_workers: int = Field(default=DEFAULT_QUESTION_WORKERS)
    context_window_tokens: int = Field(
        default=DEFAULT_CONTEXT_WINDOW_TOKENS,
        description=(
            "Hard context-window token budget. When reached, the agent forces one "
            "final answer without tool calls."
        ),
    )
    context_management_tokens: int = Field(
        default=DEFAULT_CONTEXT_MANAGEMENT_TOKENS,
        description=(
            "Soft token budget that triggers context management strategies. Set to "
            "0 to disable the context management strategy."
        ),
    )
    page_max_tokens: int = Field(
        default=DEFAULT_PAGE_MAX_TOKENS,
        description="Maximum token budget for each stored memory page.",
    )
    memory_prompt_max_pages: Optional[int] = Field(
        default=DEFAULT_MEMORY_PROMPT_MAX_PAGES,
        description=(
            "Maximum number of latest memory pages shown in the first user prompt. "
            "None shows all memory pages."
        ),
    )
    memory_tool_max_pages: int = Field(
        default=5,
        description="Maximum number of pages one memory tool call may retrieve.",
    )
    memory_ablation_mode: str = Field(
        default=DEFAULT_MEMORY_ABLATION_MODE,
        description="Page-memory ablation mode for copied ablation runners.",
    )
    memory_ablation_random_seed: Optional[int] = Field(
        default=None,
        description="Optional seed for random-page memory ablations.",
    )
    shared_memory_max_teammate_pages: Optional[int] = Field(
        default=None,
        description=(
            "Maximum number of latest pages shown per teammate in the shared-memory "
            "prompt section. None shows all teammate pages."
        ),
    )
    keep_recent_turns: int = Field(
        default=DEFAULT_KEEP_RECENT_TURNS,
        description="When truncating tool responses is not enough, keep only the most recent k turns.",
    )

    eval_task: str = Field(default="bcp")
    resume: bool = Field(
        default=True,
        description="Whether evaluation should resume from an existing result JSONL.",
    )
    eval_data_path: str = Field(default="")
    results_dir: str = Field(default="")
    logs_base_dir: str = Field(default="")
    version: str = Field(default="default")

    llm_generate_cfg: Dict[str, Any] = Field(
        default_factory=lambda: {
            "temperature": 1.0,
            "top_p": 0.95,
            "presence_penalty": 1.5,
        },
    )
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS)
    max_time_seconds: int = Field(default=DEFAULT_MAX_TIME_SECONDS)
    enable_thinking: bool = Field(default=DEFAULT_ENABLE_THINKING)
    llm_timeout: float = Field(default=DEFAULT_LLM_TIMEOUT)
    llm_stream: Optional[bool] = Field(
        default=DEFAULT_LLM_STREAM,
        description=(
            "Whether chat.completions should stream. None lets the selected agent "
            "choose its provider-safe default."
        ),
    )

    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> "Configuration":
        configurable = (
            config["configurable"] if config and "configurable" in config else {}
        )
        parser = ConfigParser()
        raw_values: dict[str, Any] = {
            name: os.environ.get(name.upper(), configurable.get(name))
            for name in cls.model_fields.keys()
        }
        values = {k: v for k, v in raw_values.items() if v is not None}
        for k, v in parser.args.__dict__.items():
            values[k] = v
        return cls(**values)
