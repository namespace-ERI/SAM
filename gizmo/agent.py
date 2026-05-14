from __future__ import annotations

from dataclasses import asdict
from typing import Any

from gizmo.config import AgentConfig, ContextConfig, ModelConfig, ToolConfig
from gizmo.tools import build_tools
from gizmo_runtime.agents.base_agent import BaseAgent, LLMConfig
from gizmo_runtime.agents.deepseek_agent import DeepSeekAgent
from gizmo_runtime.agents.glm_agent import GLMAgent
from gizmo_runtime.agents.gpt_agent import GPTAgent
from gizmo_runtime.agents.gpt_oss_agent import GPTOssAgent
from gizmo_runtime.agents.kimi_agent import KimiAgent
from gizmo_runtime.agents.qwen_agent import QwenAgent
from gizmo_runtime.context_managers import RollingSummaryContextManager


_AGENT_CLASSES: dict[str, type[BaseAgent]] = {
    "qwen": QwenAgent,
    "glm": GLMAgent,
    "kimi": KimiAgent,
    "deepseek": DeepSeekAgent,
    "gpt": GPTAgent,
    "gpt_oss": GPTOssAgent,
}


def list_agent_families() -> list[str]:
    return sorted(_AGENT_CLASSES)


class Agent:
    """Public Python entry point for Gizmo.

    This wrapper hides the legacy runtime package and exposes a compact
    cabeza-style API:

    ```python
    from gizmo import Agent

    agent = Agent(family="deepseek", model="deepseek-v4-flash", base_url="...")
    answer = agent.run("Find the answer ...")
    ```
    """

    def __init__(
        self,
        *,
        family: str = "qwen",
        model: str = "",
        api_key: str = "EMPTY",
        base_url: str = "",
        tools: str | ToolConfig | list[Any] = "web",
        context: str | ContextConfig = "none",
        system_prompt: str = "",
        max_steps: int = 150,
        max_time_seconds: float | None = None,
        config: AgentConfig | None = None,
        **llm_kwargs: Any,
    ) -> None:
        if config is None:
            model_config = ModelConfig(
                family=family,  # type: ignore[arg-type]
                model=model,
                api_key=api_key,
                base_url=base_url,
                max_tokens=llm_kwargs.pop("max_tokens", None),
                temperature=llm_kwargs.pop("temperature", None),
                top_p=llm_kwargs.pop("top_p", None),
                seed=llm_kwargs.pop("seed", None),
                timeout=float(llm_kwargs.pop("timeout", 120.0)),
                stream=llm_kwargs.pop("stream", None),
                enable_thinking=bool(llm_kwargs.pop("enable_thinking", False)),
                reasoning_effort=llm_kwargs.pop("reasoning_effort", None),
                extra_body=llm_kwargs.pop("extra_body", None),
            )
            tool_config = tools if isinstance(tools, ToolConfig) else ToolConfig(toolset=tools)  # type: ignore[arg-type]
            context_config = (
                context
                if isinstance(context, ContextConfig)
                else ContextConfig(strategy=context)  # type: ignore[arg-type]
            )
            config = AgentConfig(
                model=model_config,
                tools=tool_config,
                context=context_config,
                max_steps=max_steps,
                max_time_seconds=max_time_seconds,
                system_prompt=system_prompt,
            )
        self.config = config
        self._agent = self._build_agent(config, override_tools=tools if isinstance(tools, list) else None)

    @classmethod
    def from_env(
        cls,
        *,
        family: str = "qwen",
        tools: str = "web",
        context: str = "none",
        **kwargs: Any,
    ) -> "Agent":
        model_config = ModelConfig.from_env(family=family)  # type: ignore[arg-type]
        return cls(
            config=AgentConfig(
                model=model_config,
                tools=ToolConfig(toolset=tools),  # type: ignore[arg-type]
                context=ContextConfig(strategy=context),  # type: ignore[arg-type]
                max_steps=int(kwargs.pop("max_steps", 150)),
                max_time_seconds=kwargs.pop("max_time_seconds", None),
                system_prompt=kwargs.pop("system_prompt", ""),
            )
        )

    @staticmethod
    def _llm_config(model: ModelConfig) -> LLMConfig:
        return LLMConfig(
            max_tokens=model.max_tokens,
            temperature=model.temperature,
            top_p=model.top_p,
            seed=model.seed,
            timeout=model.timeout,
            stream=model.stream,
            enable_thinking=model.enable_thinking,
            reasoning_effort=model.reasoning_effort,
            extra_body=model.extra_body,
        )

    def _build_agent(
        self,
        config: AgentConfig,
        *,
        override_tools: list[Any] | None,
    ) -> BaseAgent:
        model = config.model
        family = model.family
        if family not in _AGENT_CLASSES:
            raise ValueError(f"Unsupported family {family!r}; expected one of {list_agent_families()}.")

        tools = (
            override_tools
            if override_tools is not None
            else build_tools(
                config.tools,
                llm_api_key=model.api_key,
                llm_base_url=model.base_url,
                llm_model=model.model,
            )
        )
        agent_kwargs: dict[str, Any] = {}
        if config.system_prompt:
            agent_kwargs["system_prompt"] = config.system_prompt

        agent = _AGENT_CLASSES[family](
            model=model.model,
            api_key=model.api_key,
            base_url=model.base_url,
            tools=tools,
            max_steps=config.max_steps,
            max_time_seconds=config.max_time_seconds,
            llm_config=self._llm_config(model),
            **agent_kwargs,
        )
        self._install_context(agent, config)
        return agent

    @staticmethod
    def _install_context(agent: BaseAgent, config: AgentConfig) -> None:
        ctx = config.context
        if ctx.strategy == "none":
            return
        if ctx.strategy != "summary":
            raise ValueError(f"Unsupported context strategy: {ctx.strategy!r}")

        model = config.model
        agent.use(
            RollingSummaryContextManager(
                model=model.model,
                api_key=ctx.summary_api_key or model.api_key,
                base_url=ctx.summary_base_url or model.base_url,
                max_input_tokens=ctx.max_input_tokens,
                summary_model=ctx.summary_model or model.model,
                summary_max_tokens=ctx.summary_max_tokens,
                summary_temperature=ctx.summary_temperature,
                request_timeout=model.timeout,
            )
        )

    @property
    def runtime(self) -> BaseAgent:
        return self._agent

    @property
    def messages(self) -> list[dict]:
        return self._agent.messages

    @property
    def trajectory(self):
        return self._agent.trajectory

    def run(self, prompt: str) -> str:
        return self._agent.run(prompt)

    def run_verbose(self, prompt: str) -> dict:
        parsed = self._agent.run_verbose(prompt)
        return {
            **parsed,
            "messages": [{"role": "system", "content": self._agent.system_prompt}, *self._agent.messages],
            "trajectory": self._agent.trajectory,
            "state": self._agent.state,
        }

    def save_trajectory(self, path: str) -> None:
        self._agent.save_trajectory(path)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.config)
