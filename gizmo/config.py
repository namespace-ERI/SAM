from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Literal


AgentFamily = Literal["qwen", "glm", "kimi", "deepseek", "gpt", "gpt_oss"]
ToolsetName = Literal["none", "web", "python", "web-python"]
ContextStrategy = Literal["none", "summary"]
TeamMode = Literal["none", "multi-memory", "agentfugue-naive", "agentfugue-swarm", "agentfugue-fugue"]


@dataclass
class ModelConfig:
    model: str = ""
    api_key: str = "EMPTY"
    base_url: str = ""
    family: AgentFamily = "qwen"
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    timeout: float = 120.0
    stream: bool | None = None
    enable_thinking: bool = False
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] | None = None

    @classmethod
    def from_env(cls, *, family: AgentFamily = "qwen") -> "ModelConfig":
        family_upper = family.upper().replace("-", "_")
        model = (
            os.environ.get(f"{family_upper}_MODEL")
            or os.environ.get("REASONING_MODEL")
            or ""
        )
        api_key = (
            os.environ.get(f"{family_upper}_API_KEY")
            or os.environ.get("REASONING_MODEL_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        base_url = (
            os.environ.get(f"{family_upper}_BASE_URL")
            or os.environ.get("REASONING_MODEL_BASE_URL")
            or ""
        )
        return cls(model=model, api_key=api_key, base_url=base_url, family=family)


@dataclass
class ToolConfig:
    toolset: ToolsetName = "web"
    serper_api_key: str = field(
        default_factory=lambda: os.environ.get("SERPER_API_KEY")
        or os.environ.get("SEARCH_API_KEY")
        or ""
    )
    scholar_api_key: str = field(
        default_factory=lambda: os.environ.get("SCHOLAR_API_KEY")
        or os.environ.get("SERPER_API_KEY")
        or os.environ.get("SERPER_KEY_ID")
        or ""
    )
    jina_api_key: str = field(default_factory=lambda: os.environ.get("JINA_API_KEY", ""))
    jina_timeout: float = field(default_factory=lambda: float(os.environ.get("JINA_TIMEOUT", "180")))
    visit_max_content_tokens: int = 95_000
    include_scholar: bool = False


@dataclass
class ContextConfig:
    strategy: ContextStrategy = "none"
    max_input_tokens: int = 64 * 1024
    summary_model: str = ""
    summary_base_url: str = ""
    summary_api_key: str = ""
    summary_max_tokens: int = 2048
    summary_temperature: float = 0.0


@dataclass
class TeamConfig:
    mode: TeamMode = "none"
    num_agents: int = 1
    agent_families: list[AgentFamily] = field(default_factory=list)
    agent_models: list[str] = field(default_factory=list)
    agent_base_urls: list[str] = field(default_factory=list)
    agent_api_keys: list[str] = field(default_factory=list)


@dataclass
class AgentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    tools: ToolConfig = field(default_factory=ToolConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    max_steps: int = 150
    max_time_seconds: float | None = None
    system_prompt: str = ""


@dataclass
class RunConfig:
    dataset: str = "bc"
    agent: AgentConfig = field(default_factory=AgentConfig)
    team: TeamConfig = field(default_factory=TeamConfig)
    question_workers: int = 1
    results_dir: str = ""
    logs_base_dir: str = ""
    version: str = "default"
