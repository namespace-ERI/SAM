"""
memory_tool.py — Gizmo BaseTool wrapper for page-based exploration memory.

Aligns with QwenMemoryTool in SAM/inference/tools.py.

The tool is stateless: mutable state (memory_pages list) lives in the caller
and is passed in at construction time as a reference. The MemoryAgent instance
(auxiliary LLM) is also supplied by the caller.
"""

import json
import random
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

    def __init__(
        self,
        memory_agent,
        memory_pages: List[Dict],
        *,
        mode: str = "none",
        max_pages: int = 5,
        random_seed: int | None = None,
        memory_state: Dict | None = None,
    ):
        super().__init__(
            name="memory",
            description=_MEMORY_DESCRIPTION,
            parameters=_MEMORY_PARAMETERS,
        )
        self._memory_agent = memory_agent
        self._memory_pages = memory_pages
        self._mode = (mode or "none").strip().lower()
        self._max_pages = max(1, int(max_pages or 5))
        self._rng = random.Random(random_seed)
        self._memory_state = memory_state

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

    def _available_page_nums(self) -> List[int]:
        return [p["page_num"] for p in self._memory_pages]

    def _latest_page_num(self) -> int | None:
        if not self._memory_pages:
            return None
        return self._memory_pages[-1]["page_num"]

    def _random_page_num(self) -> int | None:
        if not self._memory_pages:
            return None
        return self._rng.choice(self._available_page_nums())

    def _format_full_pages(self, pages: List[int]) -> str:
        if not self._memory_pages:
            return "[Memory] No exploration history available yet."

        selected_by_page = {
            page["page_num"]: page
            for page in self._memory_pages
            if page["page_num"] in pages
        }
        ordered_selected = [
            selected_by_page[page_num]
            for page_num in pages
            if page_num in selected_by_page
        ]
        if not ordered_selected:
            return (
                f"[Memory] None of the requested pages found. "
                f"Available pages: {self._available_page_nums()}"
            )

        if self._memory_state is not None:
            self._memory_state["defer_context_flush_once"] = True

        blocks = []
        for page in ordered_selected:
            raw_content = page.get("raw_content") or "[Empty page]"
            blocks.append(
                f"[Memory Page {page['page_num']} | "
                f"tokens={page.get('token_count', 'unknown')} | "
                f"entries={page.get('entry_count', 'unknown')}]\n"
                f"{raw_content}"
            )
        return "\n\n".join(blocks)

    def execute(self, pages=None, goal: str = "") -> str:
        if self._mode == "latest_page_summary":
            page_num = self._latest_page_num()
            if page_num is None:
                return "[Memory] No exploration history available yet."
            if not goal:
                return "[Memory] Error: 'goal' parameter is required."
            try:
                return self._memory_agent.consult_pages(
                    pages=[page_num],
                    goal=goal,
                    memory_pages=self._memory_pages,
                )
            except Exception as e:
                return f"[Memory] Error: {e}"

        if self._mode == "random_page_summary":
            page_num = self._random_page_num()
            if page_num is None:
                return "[Memory] No exploration history available yet."
            if not goal:
                return "[Memory] Error: 'goal' parameter is required."
            try:
                return self._memory_agent.consult_pages(
                    pages=[page_num],
                    goal=goal,
                    memory_pages=self._memory_pages,
                )
            except Exception as e:
                return f"[Memory] Error: {e}"

        if not pages:
            return "[Memory] Error: 'pages' parameter is required."
        if self._mode != "full_content" and not goal:
            return "[Memory] Error: 'goal' parameter is required."

        try:
            pages = self._parse_pages(pages)
        except Exception as e:
            return f"[Memory] Error: invalid 'pages' parameter: {e}"

        if not pages:
            return "[Memory] Error: no valid page numbers found in 'pages'."

        if len(pages) > self._max_pages:
            print(
                f"[Memory] Warning: {len(pages)} pages requested, "
                f"capping to first {self._max_pages}."
            )
            pages = pages[: self._max_pages]

        if self._mode == "full_content":
            return self._format_full_pages(pages)

        try:
            return self._memory_agent.consult_pages(
                pages=pages,
                goal=goal,
                memory_pages=self._memory_pages,
            )
        except Exception as e:
            return f"[Memory] Error: {e}"
