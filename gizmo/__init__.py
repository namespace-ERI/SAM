"""Gizmo public API.

The `gizmo` package is the stable, user-facing surface. The lower-level
`gizmo_runtime` package contains the model/tool adapters used internally.
Runtime-heavy objects are imported lazily so metadata commands can run before
optional model dependencies are installed.
"""

from gizmo.config import AgentConfig, ContextConfig, ModelConfig, RunConfig, TeamConfig, ToolConfig
from gizmo.runner import list_run_modes, run_benchmark

__version__ = "0.2.0"

__all__ = [
    "Agent",
    "AgentConfig",
    "ContextConfig",
    "ModelConfig",
    "RunConfig",
    "TeamConfig",
    "ToolConfig",
    "list_agent_families",
    "list_run_modes",
    "run_benchmark",
    "score",
]


def __getattr__(name: str):
    if name in {"Agent", "list_agent_families"}:
        try:
            from gizmo.agent import Agent, list_agent_families
        except ModuleNotFoundError as exc:
            if exc.name == "openai":
                raise ModuleNotFoundError(
                    "The public Agent API requires runtime dependencies. "
                    "Install them with `python3 -m pip install -e .`."
                ) from exc
            raise

        return {"Agent": Agent, "list_agent_families": list_agent_families}[name]
    if name == "score":
        from gizmo.eval import score

        return score
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
