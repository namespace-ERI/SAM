"""
memory_tool.py — Gizmo BaseTool wrapper for page-based exploration memory.

Aligns with QwenMemoryTool in SAM/inference/tools.py.

The tool is stateless: mutable state (memory_pages list) lives in the caller
and is passed in at construction time as a reference. The MemoryAgent instance
(auxiliary LLM) is also supplied by the caller.
"""

import json
import re
from typing import Dict, List

from gizmo_runtime.tools.base_tool import BaseTool


_MEMORY_DESCRIPTION = (
    "Recall and summarize the raw content of relevant past explorations from your memory pages. "
    "Use this tool in the following cases: "
    "(1) You need to call memory to recover the detailed content from those pages,"
    "but earlier conversation turns are no longer available in the current context; "
    "(2) You need to look up specific details and verify or cross-check the content stored in the Exploration Memory"
    "First read the bullet-point summaries under each page in the Exploration Memory section, "
    "then choose ONLY the pages whose exploration directions are directly relevant to your current goal. "
)

_MEMORY_PARAMETERS = {
    "type": "object",
    "properties": {
        "pages": {
            "type": "array",
            "items": {"type": "integer"},
            "maxItems": 5,
            "description": (
                "Page numbers to retrieve (max 5). Read the per-page summaries "
                "in Exploration Memory and select only the relevant ones."
            ),
        },
        "goal": {
            "type": "string",
            "description": "The specific information you want to extract from these pages.",
        },
    },
    "required": ["pages", "goal"],
}


class MemoryTool(BaseTool):
    """Page-based memory recall tool backed by an auxiliary MemoryAgent LLM.

    Args:
        memory_agent:  MemoryAgent instance (from SAM/inference/memory_agent.py).
        memory_pages:  Shared mutable list of page dicts; updated externally after
                       each tool round by _do_memory_update_paged().
    """

    def __init__(self, memory_agent, memory_pages: List[Dict]):
        super().__init__(
            name="memory",
            description=_MEMORY_DESCRIPTION,
            parameters=_MEMORY_PARAMETERS,
        )
        self._memory_agent = memory_agent
        self._memory_pages = memory_pages

    @staticmethod
    def _parse_pages(pages) -> List[int]:
        if isinstance(pages, list):
            raw_pages = pages
        elif isinstance(pages, int):
            raw_pages = [pages]
        elif isinstance(pages, str):
            text = pages.strip()
            if not text:
                return []

            try:
                parsed = json.loads(text)
            except Exception:
                parsed = None

            if isinstance(parsed, list):
                raw_pages = parsed
            elif isinstance(parsed, int):
                raw_pages = [parsed]
            else:
                tokens = re.split(r"[\s,]+", text.strip("[]"))
                raw_pages = [tok for tok in tokens if tok]
        else:
            raw_pages = [pages]

        parsed_pages = []
        for page in raw_pages:
            if isinstance(page, int):
                parsed_pages.append(page)
                continue
            page_text = str(page).strip()
            if not page_text:
                continue
            parsed_pages.append(int(page_text))
        return parsed_pages

    def execute(self, pages, goal: str) -> str:
        if not pages:
            return "[Memory] Error: 'pages' parameter is required."
        if not goal:
            return "[Memory] Error: 'goal' parameter is required."

        try:
            pages = self._parse_pages(pages)
        except Exception as e:
            return f"[Memory] Error: invalid 'pages' parameter: {e}"

        if not pages:
            return "[Memory] Error: no valid page numbers found in 'pages'."

        if len(pages) > 5:
            print(f"[Memory] Warning: {len(pages)} pages requested, capping to first 5.")
            pages = pages[:5]

        try:
            return self._memory_agent.consult_pages(
                pages=pages,
                goal=goal,
                memory_pages=self._memory_pages,
            )
        except Exception as e:
            return f"[Memory] Error: {e}"
