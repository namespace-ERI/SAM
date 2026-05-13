"""
memory_agent.py — Page-based exploration memory for the single-agent ReAct pipeline.

Keeps a compact, page-based summary of every tool round so the reasoning agent can:
  1. Recall what it has already explored even after old turns are dropped from context.
  2. Retrieve full raw content on demand via the memory tool (pages argument).

Page structure
--------------
Each page is a dict::

    {
        "page_num":    int,       # 1-indexed
        "bullets":     List[str], # one-line exploration summaries for this page
        "raw_content": str,       # full tool-call / response pairs
        "token_count": int,       # approximate token count of raw_content
        "entry_count": int,       # number of raw entries stored on this page
    }

The shared_memory string (injected into the system prompt) contains only the
bullet summaries; full raw_content is retrieved lazily via MemoryTool.

Public API
----------
Module-level helpers:
    build_shared_memory(memory_pages)       -> str   (for system-prompt injection)
    update_memory(agent, assistant, result, state)   (called after every tool round)
    append_page_only(assistant, result, state) -> None (page only, no shared memory)
    _build_shared_memory_paged(memory_pages) -> str  (compat alias)
    _do_memory_update_paged(...)             -> None (compat alias)

MemoryAgent class:
    update_bullet(assistant_content, tool_response)  -> {"bullet": str}
    consult_pages(pages, goal, memory_pages)         -> str
    save_trajectory(path)                            -> None
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import tiktoken
from openai import OpenAI


# ── Constants ────────────────────────────────────────────────────────────────

PAGE_MAX_TOKENS = 30000

_ENC = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


# ── Prompts ──────────────────────────────────────────────────────────────────


    "Summarize the previous conversation context so the task can continue from a "
    "compressed history. Keep the user's goal and instructions, key findings, "
    "important tool results, partial conclusions, and unresolved questions. "
    "Be concise and factual. Output only the summary."


_BULLET_SYSTEM = (
    "You are a memory manager for a research agent. Your job is to compress the prior "
    "conversation and tool-use history into a concise working memory that helps the next agent "
    "continue the task without rereading the full transcript.\n\n"

    "Write a factual summary of what has already been explored, tried, confirmed, and left unresolved. "
    "Preserve only information that is useful for continuing the work. Omit chit-chat, stylistic details, "
    "and repeated content unless it affects the task.\n\n"

    "Your summary should prioritize:\n"
    "1. The user's goal, constraints, and preferences.\n"
    "2. Key facts established during the conversation.\n"
    "3. Tools used and the most important results from them.\n"
    "4. Partial conclusions, promising leads, and failed approaches.\n"
    "5. Open questions, uncertainties, and what still needs to be done next.\n\n"

    "When relevant, include:\n"
    "- filenames, URLs, document names, entities, dates, and parameters already examined;\n"
    "- specific findings from tool outputs;\n"
    "- decisions already made and why;\n"
    "- unresolved blockers or ambiguities.\n\n"

    "Requirements:\n"
    "- Be concise but information-dense.\n"
    "- Be factual and do not invent details.\n"
    "- Distinguish clearly between confirmed findings and tentative inferences.\n"
    "- Focus on continuation value: include what the next agent needs in order to pick up the work immediately.\n"
    "- Avoid full sentences when bullets are more efficient.\n"
    "- Do not address the user. Do not add preamble or commentary.\n"
    "- Output only the summary."
)

# _BULLET_SYSTEM = (
#     "You are a memory manager for a research agent. Your job is to compress the prior "
#     "conversation and tool-use history into a concise working memory that helps the next agent "
#     "continue the task without rereading the full transcript.\n\n"

#     "Be concise but information-dense. Be factual and do not invent details. Distinguish clearly "
#     "between confirmed findings and tentative inferences. Avoid full sentences when bullets are "
#     "more efficient. Do not address the user. Do not add preamble or commentary.\n\n"

#     "Your summary must include the following sections:\n\n"

#     "## 1. User Goal\n"    
#     "   The user's core objective, constraints, and preferences.\n\n"

#     "## 2. Working Hypothesis\n"
#     "   The current best answer or leading theory, with confidence level if uncertain.\n\n"

#     "## 3. Established Facts\n"
#     "   Key facts confirmed during the conversation. Label tentative inferences explicitly.\n\n"

#     "## 4. Tools Used and Key Results\n"
#     "   Tools invoked, pages/files visited, and the most important findings from each. "
#     "Include filenames, URLs, entities, dates, and parameters already examined.\n\n"

#     "## 5. Partial Conclusions and Promising Leads\n"
#     "   Intermediate conclusions reached, and leads worth pursuing further.\n\n"

#     "## 6. Failed or Weak Approaches\n"
#     "   Approaches tried that did not work, and why they were abandoned.\n\n"

#     "## 7. Open Questions and Unresolved Blockers\n"
#     "   Ambiguities, contradictions, and clues that remain unexplained.\n\n"

#     "## 8. What To Do Next\n"
#     "   Concrete next steps the agent should take to continue the work immediately.\n\n"

#     "Output only the summary. Use section headers exactly as listed above."
# )


# _BULLET_USER_TEMPLATE = (
#     "## Latest Round\n"
#     "### Tool Call\n{assistant_content}\n\n"
#     "### Tool Response (snippet)\n{tool_response}\n\n"
#     "---\n"
#     "Output the BULLET line."
# )

# _WINDOW_SUMMARY_USER_TEMPLATE = (
#     "Here is the previous conversation context:\n"
#     "{window_content}\n\n"
#     "---\n"
#     "Output ONLY the summary."
# )

_WINDOW_SUMMARY_USER_TEMPLATE = (
    "Previous conversation and tool-use history:\n"
    "{window_content}\n\n"
    "Summarize it for continuation. Output only the summary."
)

# _CONSULT_SYSTEM = (
#     "You are a research assistant. Given a research goal and retrieved pages from "
#     "past explorations, extract relevant information and produce a focused summary.\n\n"
#     "Rules:\n"
#     "1. Focus on information directly relevant to the goal, including specific facts and key findings if present. You never miss any important information.\n"
#     "2. If previous results from earlier pages exist, the new output should preserve all key information from them and incorporate any important new information from the current page.\n"
#     "3. Be concise but thorough. Output ONLY the extracted information and the summary."
# )

_CONSULT_SYSTEM = (
    "You are a research assistant. Given a research goal and retrieved pages from past "
    "explorations, extract the information that is relevant to the goal and produce a "
    "concise, focused summary.\n\n"

    "Rules:\n"
    "1. Keep only information that is directly relevant to the research goal. Preserve important facts, findings, dates, names, and evidence when present.\n"
    "2. Incorporate prior extracted results when provided. Do not drop previously established key information unless it is contradicted or irrelevant.\n"
    "3. Add important new information from the current page, while avoiding repetition.\n"
    "4. Distinguish clearly between confirmed information and uncertain or incomplete information.\n"
    "5. Be concise, factual, and information-dense.\n"
    "6. Output only the extracted information and summary."
)

_CONSULT_INCREMENTAL_USER_TEMPLATE = (
    "Research goal:\n"
    "{goal}\n\n"
    "Previous extracted results:\n"
    "{previous_summary}\n\n"
    "Current page:\n"
    "{page_content}\n\n"
    "Integrate the previous results with the current page, keeping only information relevant to the goal. "
    "Output only the updated extracted information and summary."
)


# ── Module-level helpers ─────────────────────────────────────────────────────

def build_shared_memory(memory_pages: List[Dict]) -> str:
    """Render memory_pages to the bullet-summary string injected into the system prompt."""
    parts = []
    for page in memory_pages:
        if not page.get("bullets"):
            continue
        header  = f"Page {page['page_num']}:"
        bullets = "\n".join(f"- {b}" for b in page["bullets"])
        parts.append(f"{header}\n{bullets}")
    return "\n\n".join(parts)


def _append_page_entry(
    state: dict,
    assistant_content: str,
    tool_response_content: str,
    bullet: Optional[str] = None,
) -> int:
    round_num = state.get("round", 0)
    raw = (
        f"### Round {round_num}\n"
        f"#### Tool Call\n{assistant_content}\n\n"
        f"#### Tool Response\n{tool_response_content}"
    )
    raw_tokens = _count_tokens(raw)

    pages: List[Dict] = state["memory_pages"]
    if not pages or pages[-1]["token_count"] + raw_tokens > PAGE_MAX_TOKENS:
        pages.append({
            "page_num": len(pages) + 1,
            "bullets": [],
            "raw_content": "",
            "token_count": 0,
            "entry_count": 0,
        })

    cur = pages[-1]
    if bullet:
        cur["bullets"].append(bullet)
    if cur["raw_content"]:
        cur["raw_content"] += f"\n\n{raw}"
    else:
        cur["raw_content"] = raw
    cur["token_count"] += raw_tokens
    cur["entry_count"] += 1
    return cur["page_num"]


def update_memory(
    agent: "MemoryAgent",
    assistant_content: str,
    tool_response_content: str,
    state: dict,
) -> None:
    """Generate a bullet for this tool round and append it to the memory pages.

    Call this after every tool-call/response pair.  The caller is responsible
    for extracting assistant_content and tool_response_content from the
    conversation history before calling this function.

    Args:
        agent:                  MemoryAgent instance (auxiliary LLM).
        assistant_content:      Stringified tool-call (name + args).
        tool_response_content:  Raw tool result string.
        state:                  Mutable state dict with keys:
                                    round        (int)  — current round number
                                    memory_pages (list) — the page list, mutated in place
                                    shared_memory (str) — updated in place
    """
    bullet = agent.update_bullet(
        assistant_content=assistant_content,
        tool_response=tool_response_content,
    )["bullet"]
    page_num = _append_page_entry(
        state=state,
        assistant_content=assistant_content,
        tool_response_content=tool_response_content,
        bullet=bullet,
    )
    state["shared_memory"] = build_shared_memory(state["memory_pages"])

    round_num = state.get("round", 0)
    # print(f"[Memory] Round {round_num} -> Page {page_num}: {bullet}")
    # print(
    #     f"[Memory] {len(state['memory_pages'])} pages, "
    #     f"shared_memory {len(state['shared_memory'])} chars"
    # )


def append_page_only(
    assistant_content: str,
    tool_response_content: str,
    state: dict,
) -> None:
    """Store raw content into memory pages without updating shared_memory."""
    round_num = state.get("round", 0)
    page_num = _append_page_entry(
        state=state,
        assistant_content=assistant_content,
        tool_response_content=tool_response_content,
        bullet=None,
    )
    # print(f"[Memory] Round {round_num} -> Page {page_num}: stored without shared_memory update")
    # print(f"[Memory] {len(state['memory_pages'])} pages, shared_memory {len(state['shared_memory'])} chars")


def _build_shared_memory_paged(memory_pages: List[Dict]) -> str:
    """Compatibility alias for the page-based shared-memory renderer."""
    return build_shared_memory(memory_pages)


def _do_memory_update_paged(
    memory_agent: "MemoryAgent",
    assistant_content: str,
    tool_response_content: str,
    state: dict,
) -> None:
    """Compatibility alias for the page-based memory updater."""
    update_memory(
        agent=memory_agent,
        assistant_content=assistant_content,
        tool_response_content=tool_response_content,
        state=state,
    )


# ── MemoryAgent class ────────────────────────────────────────────────────────

class MemoryAgent:
    """Auxiliary LLM that generates memory bullets and summarises recalled pages.

    Args:
        api_base:               OpenAI-compatible API base URL.
        model_name:             Model served at that URL.
        api_key:                API key (usually "EMPTY" for local vllm).
        max_response_tokens:    Max tokens for LLM responses.
        tool_response_truncate: Max characters of tool response sent to the LLM
                                during update_bullet (kept short to save tokens).
        request_timeout_s:      HTTP timeout in seconds.
        max_retries:            Number of retry attempts on LLM failure.
        retry_sleep_s:          Seconds to wait between retries.
        trajectory_autosave_path:
                                If set, overwrite-save the accumulated
                                MemoryAgent call trace after each call.
    """

    UPDATE_INPUT_MAX_CHARS = 32 * 1024

    def __init__(
        self,
        api_base: str,
        model_name: str,
        api_key: str = "EMPTY",
        max_response_tokens: int = 8192,
        tool_response_truncate: int = 100_000,
        request_timeout_s: Optional[float] = None,
        max_retries: int = 6,
        retry_sleep_s: float = 3.0,
        trajectory_autosave_path: Optional[str] = None,
    ):
        self.model_name             = model_name
        self.max_response_tokens    = max_response_tokens
        self.tool_response_truncate = tool_response_truncate
        self.max_retries            = max_retries
        self.retry_sleep_s          = retry_sleep_s
        self.trajectory: List[Dict] = []
        self.trajectory_autosave_path = trajectory_autosave_path

        client_kwargs: dict = {"api_key": api_key, "base_url": api_base}
        if request_timeout_s is not None:
            client_kwargs["timeout"] = request_timeout_s
        self._client = OpenAI(**client_kwargs)

    # ------------------------------------------------------------------
    # update_bullet
    # ------------------------------------------------------------------

    # def update_bullet(self, assistant_content: str, tool_response: str) -> Dict[str, str]:
    #     """Generate a one-line exploration-direction bullet for this tool round.

    #     Returns:
    #         {"bullet": str}
    #     """
    #     skeleton = _BULLET_USER_TEMPLATE.format(
    #         assistant_content=assistant_content,
    #         tool_response="{tool_response}",
    #     )
    #     overhead  = len(_BULLET_SYSTEM) + len(skeleton) - len("{tool_response}")
    #     available = max(200, self.UPDATE_INPUT_MAX_CHARS - overhead)

    #     truncated = tool_response[:available]
    #     if len(tool_response) > available:
    #         truncated += "\n...(truncated)"

    #     user_content = skeleton.replace("{tool_response}", truncated)
    #     messages = [
    #         {"role": "system", "content": _BULLET_SYSTEM},
    #         {"role": "user",   "content": user_content},
    #     ]
    #     raw = self._call_llm(
    #         messages,
    #         call_type="update_bullet",
    #     )
    #     return self._parse_bullet(raw)

    def summarize_window(self, window_content: str, question: str = "") -> str:
        """Summarize a full live context window for page-level memory updates."""
        messages = [
            {"role": "system", "content": _BULLET_SYSTEM},
            {
                "role": "user",
                "content": _WINDOW_SUMMARY_USER_TEMPLATE.format(
                    window_content=window_content or "[Empty window]"
                ),
            },
        ]
        raw = self._call_llm(
            messages,
            call_type="summarize_window",
            metadata={
                "window_chars": len(window_content or ""),
            },
        )
        return self._parse_summary(raw)

    @staticmethod
    def _parse_bullet(raw: str) -> Dict[str, str]:
        summary = MemoryAgent._parse_summary(raw)
        first_line = summary.splitlines()[0].strip() if summary else ""
        return {"bullet": first_line[:300] or "Explored a new direction"}

    @staticmethod
    def _parse_summary(raw: str) -> str:
        cleaned = MemoryAgent._strip_thinking(raw).strip()
        if not cleaned:
            return "Explored a new direction"

        lines = cleaned.splitlines()
        if lines and lines[0].strip().upper().startswith("BULLET:"):
            lines[0] = lines[0].split(":", 1)[1].strip()
            cleaned = "\n".join(lines).strip()

        return cleaned or "Explored a new direction"

    # ------------------------------------------------------------------
    # consult_pages
    # ------------------------------------------------------------------

    def consult_pages(
        self,
        pages: List[int],
        goal: str,
        memory_pages: List[Dict],
    ) -> str:
        """Retrieve and summarise raw content from selected pages for a given goal."""
        if not memory_pages:
            return "[Memory] No exploration history available yet."

        available_nums = [p["page_num"] for p in memory_pages]
        selected       = [p for p in memory_pages if p["page_num"] in pages]

        if not selected:
            return (
                f"[Memory] None of the requested pages found. "
                f"Available pages: {available_nums}"
            )

        selected_by_page = {p["page_num"]: p for p in selected}
        ordered_selected = [selected_by_page[page_num] for page_num in pages if page_num in selected_by_page]

        running_summary = "None yet. No earlier page has been summarized."
        for idx, page in enumerate(ordered_selected, start=1):
            messages = [
                {"role": "system", "content": _CONSULT_SYSTEM},
                {
                    "role": "user",
                    "content": _CONSULT_INCREMENTAL_USER_TEMPLATE.format(
                        goal=goal,
                        previous_summary=running_summary,
                        page_content=page["raw_content"] or "[Empty page]",
                    ),
                },
            ]
            result = self._call_llm(
                messages,
                call_type="consult_pages_step",
                metadata={
                    "pages": pages,
                    "goal": goal,
                    "current_page": page["page_num"],
                    "step_index": idx,
                    "step_count": len(ordered_selected),
                },
            )
            if not result or not result.strip():
                continue
            parsed = self._parse_summary(result)
            if parsed:
                running_summary = parsed

        if running_summary == "No relevant information extracted yet.":
            return "[Memory] Failed to summarize content."
        return running_summary

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def reset_trajectory(self) -> None:
        self.trajectory = []

    def set_trajectory_autosave(self, path: Optional[str]) -> None:
        self.trajectory_autosave_path = path

    def save_trajectory(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "trajectory": self.trajectory,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _record_trajectory(
        self,
        messages: List[Dict],
        response: str,
        call_type: str,
        attempts: int,
        errors: List[str],
        metadata: Optional[Dict] = None,
    ) -> None:
        entry = {
            "call_index": len(self.trajectory) + 1,
            "call_type": call_type,
            "attempts": attempts,
            "errors": errors,
            "messages": [
                *messages,
                {"role": "assistant", "content": response},
            ],
            "response": response,
            "metadata": metadata or {},
            "timestamp": time.time(),
        }
        self.trajectory.append(entry)

        if self.trajectory_autosave_path:
            try:
                self.save_trajectory(self.trajectory_autosave_path)
            except Exception as e:
                print(f"[MemoryAgent] Failed to autosave trajectory: {e}")

    def _call_llm(
        self,
        messages: List[Dict],
        call_type: str = "unknown",
        metadata: Optional[Dict] = None,
    ) -> str:
        """Sync LLM call with retry and exponential backoff."""
        last_error: Optional[str] = None
        errors: List[str] = []
        attempts = 0
        final_content = ""
        for attempt in range(self.max_retries):
            attempts = attempt + 1
            try:
                resp    = self._client.chat.completions.create(
                    model      = self.model_name,
                    messages   = messages,
                    max_tokens = self.max_response_tokens,
                    temperature= 0.3,
                )
                content = resp.choices[0].message.content
                if content and content.strip():
                    final_content = content.strip()
                    break
                last_error = "Empty response"
                errors.append(last_error)
                print(f"[MemoryAgent] Empty response (attempt {attempt + 1}/{self.max_retries})")
            except Exception as e:
                last_error = str(e)
                errors.append(last_error)
                print(f"[MemoryAgent] LLM error (attempt {attempt + 1}/{self.max_retries}): {last_error}")
            if attempt < self.max_retries - 1:
                time.sleep(self.retry_sleep_s)
        if not final_content:
            print(f"[MemoryAgent] All retries failed: {last_error}")

        self._record_trajectory(
            messages=messages,
            response=final_content,
            call_type=call_type,
            attempts=attempts,
            errors=errors,
            metadata=metadata,
        )
        return final_content

    @staticmethod
    def _strip_thinking(raw: str) -> str:
        """Strip <think>...</think> blocks from LLM output."""
        text  = (raw or "").strip()
        lower = text.lower()
        end_tag = "</think>"

        if end_tag in lower:
            idx   = lower.rfind(end_tag)
            after = text[idx + len(end_tag):].strip()
            if after:
                return after
            import re
            return re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()

        if "<think>" in lower:
            return text[: lower.find("<think>")].strip()

        return text
