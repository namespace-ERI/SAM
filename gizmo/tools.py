from __future__ import annotations

from gizmo.config import ToolConfig
from gizmo_runtime.tools.base_tool import BaseTool
from gizmo_runtime.tools.echo_tool import EchoTool
from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool
from gizmo_runtime.tools.python_tool import PythonTool
from gizmo_runtime.tools.search_tool import SearchTool
from gizmo_runtime.tools.visit_tool import VisitTool


def build_tools(
    config: ToolConfig,
    *,
    llm_api_key: str,
    llm_base_url: str,
    llm_model: str,
) -> list[BaseTool]:
    """Build the standard web/python toolset for the public Agent API."""
    if config.toolset == "none":
        return []

    tools: list[BaseTool] = []
    if config.toolset in {"web", "web-python"}:
        tools.append(SearchTool(api_key=config.serper_api_key))
        if config.include_scholar:
            tools.append(GoogleScholarTool(api_key=config.scholar_api_key))
        tools.append(
            VisitTool(
                jina_api_key=config.jina_api_key,
                llm_api_key=llm_api_key,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
                max_content_tokens=config.visit_max_content_tokens,
                jina_timeout=config.jina_timeout,
            )
        )

    if config.toolset in {"python", "web-python"}:
        tools.append(PythonTool())

    return tools


__all__ = [
    "BaseTool",
    "EchoTool",
    "GoogleScholarTool",
    "PythonTool",
    "SearchTool",
    "VisitTool",
    "build_tools",
]
