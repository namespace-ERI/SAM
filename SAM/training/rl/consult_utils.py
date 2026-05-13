"""Shared helpers for consult-focused RL training hooks."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_PREVIOUS_SUMMARY = "None yet. No earlier page has been summarized."

CONSULT_SYSTEM = (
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

CONSULT_INCREMENTAL_USER_TEMPLATE = (
    "Research goal:\n"
    "{goal}\n\n"
    "Previous extracted results:\n"
    "{previous_summary}\n\n"
    "Current page:\n"
    "{page_content}\n\n"
    "Integrate the previous results with the current page, keeping only information relevant to the goal. "
    "Output only the updated extracted information and summary."
)

ANSWERER_SYSTEM = (
    "You answer the user's question using only the provided consulted memory summary.\n"
    "If the consulted memory is insufficient, output exactly `INSUFFICIENT_INFO`.\n"
    "Output only the final short answer, with no explanation."
)

ANSWERER_USER_TEMPLATE = (
    "Question:\n"
    "{question}\n\n"
    "Consulted memory summary:\n"
    "{consult_summary}\n\n"
    "Return only the final short answer."
)


def build_consult_prompt_messages(goal: str, previous_summary: str, page_content: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": CONSULT_SYSTEM},
        {
            "role": "user",
            "content": CONSULT_INCREMENTAL_USER_TEMPLATE.format(
                goal=(goal or "").strip(),
                previous_summary=(previous_summary or DEFAULT_PREVIOUS_SUMMARY).strip(),
                page_content=(page_content or "[Empty page]").strip(),
            ),
        },
    ]


def build_answerer_messages(question: str, consult_summary: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": ANSWERER_SYSTEM},
        {
            "role": "user",
            "content": ANSWERER_USER_TEMPLATE.format(
                question=(question or "").strip(),
                consult_summary=(consult_summary or "").strip(),
            ),
        },
    ]


def validate_qwen35_message_sequence(
    messages: List[Dict[str, Any]],
    *,
    allow_tool: bool = False,
    require_user_before_assistant: bool = True,
    context: str = "messages",
) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{context} must be a non-empty list of chat messages.")

    allowed_roles = {"system", "user", "assistant"}
    if allow_tool:
        allowed_roles.add("tool")

    first_system_index: Optional[int] = None
    user_seen = False
    prev_role: Optional[str] = None

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"{context}[{index}] must be a dict, got {type(message)!r}.")

        role = message.get("role")
        if role not in allowed_roles:
            raise ValueError(f"{context}[{index}] has unsupported role {role!r}. Allowed roles: {sorted(allowed_roles)}")

        if role == "system":
            if first_system_index is None:
                first_system_index = index
            if index != 0:
                raise ValueError(f"{context}[{index}] is a system message, but Qwen3.5 requires system to appear only at the beginning.")
            if prev_role is not None:
                raise ValueError(f"{context}[{index}] inserts a system message after the conversation has started.")

        if role == "user":
            user_seen = True

        if role == "assistant" and require_user_before_assistant and not user_seen:
            raise ValueError(f"{context}[{index}] is an assistant message before any user message.")

        if role == "tool":
            if not allow_tool:
                raise ValueError(f"{context}[{index}] is a tool message, but tool messages are not allowed in this context.")
            if prev_role not in {"assistant", "tool"}:
                raise ValueError(
                    f"{context}[{index}] is a tool message that does not follow an assistant/tool turn."
                )
            tool_call_id = message.get("tool_call_id")
            if not tool_call_id:
                raise ValueError(f"{context}[{index}] is missing required `tool_call_id`.")

        prev_role = role

    if require_user_before_assistant and any((msg or {}).get("role") == "assistant" for msg in messages) and not user_seen:
        raise ValueError(f"{context} contains assistant messages but no user message.")


def strip_thinking(raw: str) -> str:
    text = (raw or "").strip()
    lower = text.lower()
    end_tag = "</think>"
    if end_tag in lower:
        idx = lower.rfind(end_tag)
        after = text[idx + len(end_tag) :].strip()
        if after:
            return after
        return re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    if "<think>" in lower:
        return text[: lower.find("<think>")].strip()
    return text


def parse_response_text(response: Any) -> str:
    if response is None:
        return ""
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    choices = getattr(response, "choices", None) or []
    if choices:
        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is None and isinstance(choice, dict):
            message = choice.get("message")
        content = getattr(message, "content", None) if message is not None else None
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content") or ""
                else:
                    text = getattr(item, "text", None) or getattr(item, "content", None) or str(item)
                if text:
                    parts.append(str(text))
            return "\n".join(parts).strip()
    return str(response)


def parse_summary(raw: str) -> str:
    cleaned = strip_thinking(raw).strip()
    if not cleaned:
        return "No relevant information extracted yet."
    lines = cleaned.splitlines()
    if lines and lines[0].strip().upper().startswith("BULLET:"):
        lines[0] = lines[0].split(":", 1)[1].strip()
        cleaned = "\n".join(lines).strip()
    return cleaned or "No relevant information extracted yet."


def answer_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "; ".join(answer_to_text(item) for item in value)
    return str(value)


def normalize_whitespace(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def strip_code_fences(text: str) -> str:
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
    return stripped.strip()


def unwrap_answer_text(text: str) -> str:
    cleaned = strip_code_fences(answer_to_text(text)).strip()
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = unicodedata.normalize("NFKC", cleaned)

    while True:
        updated = cleaned.strip()
        wrappers = (
            ("\\boxed{", "}"),
            ("{", "}"),
            ("[", "]"),
            ("(", ")"),
            ("<", ">"),
            ("`", "`"),
            ("$", "$"),
            ("\\(", "\\)"),
            ("\\[", "\\]"),
        )
        for prefix, suffix in wrappers:
            if updated.startswith(prefix) and updated.endswith(suffix):
                updated = updated[len(prefix) : len(updated) - len(suffix)].strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


def normalize_answer_for_match(value: Any) -> str:
    text = unwrap_answer_text(answer_to_text(value))
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = normalize_whitespace(text)
    return text.strip("\"'.,;: ")


def canonicalize_answer_for_match(value: Any) -> str:
    text = normalize_answer_for_match(value).lower()
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def clean_extracted_answer_candidate(candidate: str) -> str:
    cleaned = unwrap_answer_text(candidate)
    cleaned = re.sub(
        r"^(?:exact\s+answer|final\s+answer|answer|final)\s*[:：-]\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^(?:the\s+)?answer\s+is\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()
    return cleaned or "None"


def extract_final_answer_from_response(response: str) -> str:
    cleaned = strip_code_fences(response or "").replace("**", "").strip()
    if not cleaned:
        return "None"

    boxed_matches = re.findall(r"\\boxed\{([^{}]+)\}", cleaned)
    if boxed_matches:
        return clean_extracted_answer_candidate(boxed_matches[-1])

    label_patterns = (
        r"(?:exact\s+answer)\s*[:：-]\s*(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
        r"(?:final\s+answer)\s*[:：-]\s*(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
        r"(?:^|\n)\s*(?:answer)\s*[:：-]\s*(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
        r"(?:the\s+)?answer\s+is\s+(.+?)(?=(?:\s{2,}|\n)\s*(?:confidence|explanation)\b|$)",
    )
    for pattern in label_patterns:
        matches = re.findall(pattern, cleaned, flags=re.IGNORECASE | re.DOTALL)
        for candidate in reversed(matches):
            answer = clean_extracted_answer_candidate(candidate.splitlines()[0].strip())
            if answer and answer.lower() != "confidence":
                return answer

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r"^(?:confidence|explanation)\b", line, flags=re.IGNORECASE):
            continue
        answer = clean_extracted_answer_candidate(line)
        if answer:
            return answer

    return "None"


def extract_choice_letter(value: Any) -> Optional[str]:
    text = normalize_answer_for_match(value)
    if not text:
        return None

    direct_match = re.fullmatch(r"\(?([A-Z])\)?", text, flags=re.IGNORECASE)
    if direct_match:
        return direct_match.group(1).upper()

    patterns = (
        r"(?:answer|option|choice)\s*(?:is|=|:)?\s*\(?([A-Z])\)?",
        r"^\(?([A-Z])\)?[.)]?$",
    )
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    return None


def try_parse_float(value: Any) -> Optional[float]:
    text = normalize_answer_for_match(value)
    if not text:
        return None
    numeric = text.replace(",", "")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", numeric):
        return None
    try:
        return float(numeric)
    except ValueError:
        return None


def answers_match(correct_answer: Any, extracted_answer: str) -> Tuple[bool, str]:
    gold_choice = extract_choice_letter(correct_answer)
    pred_choice = extract_choice_letter(extracted_answer)
    if gold_choice and pred_choice:
        return gold_choice == pred_choice, "choice_letter"

    gold_number = try_parse_float(correct_answer)
    pred_number = try_parse_float(extracted_answer)
    if gold_number is not None and pred_number is not None:
        tolerance = max(1e-6, 1e-4 * max(abs(gold_number), 1.0))
        return abs(gold_number - pred_number) <= tolerance, "numeric"

    gold_canon = canonicalize_answer_for_match(correct_answer)
    pred_canon = canonicalize_answer_for_match(extracted_answer)
    if not gold_canon or not pred_canon:
        return False, "empty"

    if gold_canon == pred_canon:
        return True, "canonical_exact"

    gold_tokens = normalize_answer_for_match(correct_answer).split()
    pred_tokens = normalize_answer_for_match(extracted_answer).split()
    if min(len(gold_tokens), len(pred_tokens)) <= 6:
        if gold_canon in pred_canon or pred_canon in gold_canon:
            return True, "short_containment"

    return False, "canonical_mismatch"
