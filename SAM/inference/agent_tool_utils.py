import json
import re
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional runtime dependency
    tiktoken = None

from gizmo_runtime.prompts.system_prompt import (
    BC_QWEN_SYSTEM_PROMPT,
    BC_QWEN_SYSTEM_PROMPT_MULTI,
    BCP_QWEN_SYSTEM_PROMPT,
    BCP_QWEN_SYSTEM_PROMPT_MULTI,
    DEEPSEEK_SYSTEM_PROMPT,
    GLM_SYSTEM_PROMPT,
    build_hle_kimi_system_prompt,
    HLE_QWEN_SYSTEM_PROMPT,
    HLE_QWEN_SYSTEM_PROMPT_MULTI,
    HLE_NATIVE_SYSTEM_PROMPT,
    KIMI_SYSTEM_PROMPT,
    QWEN_SYSTEM_PROMPT,
    QWEN_SYSTEM_PROMPT_MULTI,
    WS_QWEN_SYSTEM_PROMPT,
    WS_QWEN_SYSTEM_PROMPT_ZH,
    WS_QWEN_SYSTEM_PROMPT_MULTI,
    WS_QWEN_SYSTEM_PROMPT_MULTI_ZH,
    WS_NATIVE_SYSTEM_PROMPT,
    WS_NATIVE_MULTI_SYSTEM_PROMPT,
    WS_NATIVE_SYSTEM_PROMPT_ZH,
    WS_NATIVE_MULTI_SYSTEM_PROMPT_ZH,
)
if TYPE_CHECKING:
    from gizmo_runtime.tools.local_search_tool import LocalSearchTool
    from gizmo_runtime.tools.local_visit_tool import LocalVisitTool
    from gizmo_runtime.tools.search_tool import SearchTool
    from gizmo_runtime.tools.visit_tool import VisitTool


CorpusSearcher = Union["LocalSearchTool", "SearchTool"]


def stringify_content_for_budget(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
            else:
                text = str(item)
            if text:
                parts.append(str(text))
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def stringify_message_for_budget(
    message: dict,
    *,
    include_native_fields: bool = False,
) -> str:
    content = stringify_content_for_budget(message.get("content")).strip()
    if not include_native_fields:
        return content

    parts: list[str] = []
    reasoning = stringify_content_for_budget(
        message.get("reasoning_content")
        or message.get("reasoning")
        or message.get("reasoning_details")
        or message.get("thinking")
    ).strip()
    tool_calls = message.get("tool_calls") or []
    tool_call_text = ""
    if tool_calls:
        try:
            tool_call_text = json.dumps(tool_calls, ensure_ascii=False)
        except TypeError:
            tool_call_text = str(tool_calls)

    if reasoning:
        parts.append(reasoning)
    if content:
        parts.append(content)
    if tool_call_text:
        parts.append(tool_call_text)
    return "\n\n".join(parts).strip()


def count_text_tokens_for_budget(text: str, encoder) -> int:
    if encoder is not None:
        return len(encoder.encode(str(text or "")))
    return len(str(text or "").split())


def count_messages_for_budget(
    messages: list[dict],
    encoder,
    *,
    include_native_fields: bool = False,
) -> int:
    total = 0
    for message in messages:
        text = stringify_message_for_budget(
            message,
            include_native_fields=include_native_fields,
        )
        if text:
            total += count_text_tokens_for_budget(text, encoder)
    return total

_DATASET_ALIASES = {
    "bcp": "bcp",
    "browsecompplus": "bcp",
    "browsecomp_plus": "bcp",
    "browsecomp-plus": "bcp",
    "bc": "bc",
    "browsecomp": "bc",
    "bc_zh": "bc_zh",
    "bc-zh": "bc_zh",
    "browsecomp_zh": "bc_zh",
    "browsecomp-zh": "bc_zh",
    "browsecompzh": "bc_zh",
    "ws": "ws",
    "widesearch": "ws",
    "wide_search": "ws",
    "wide-search": "ws",
    "hle": "hle",
    "humanitys_last_exam": "hle",
    "humanitys-last-exam": "hle",
    "humanitys_last_exam_text": "hle",
}

_AGENT_FAMILY_ALIASES = {
    "qwen": "qwen",
    "glm": "glm",
    "zhipu": "glm",
    "bigmodel": "glm",
    "kimi": "kimi",
    "moonshot": "kimi",
    "deepseek": "deepseek",
    "deepseek-v4": "deepseek",
    "ds": "deepseek",
}

_QWEN_SYSTEM_PROMPTS_BY_DATASET = {
    "bcp": BCP_QWEN_SYSTEM_PROMPT,
    "bc": BC_QWEN_SYSTEM_PROMPT,
    "bc_zh": BC_QWEN_SYSTEM_PROMPT,
    "ws": WS_QWEN_SYSTEM_PROMPT,
    "hle": HLE_QWEN_SYSTEM_PROMPT,
}

_QWEN_MULTI_SYSTEM_PROMPTS_BY_DATASET = {
    "bcp": BCP_QWEN_SYSTEM_PROMPT_MULTI,
    "bc": BC_QWEN_SYSTEM_PROMPT_MULTI,
    "bc_zh": BC_QWEN_SYSTEM_PROMPT_MULTI,
    "ws": WS_QWEN_SYSTEM_PROMPT_MULTI,
    "hle": HLE_QWEN_SYSTEM_PROMPT_MULTI,
}

_QWEN_ZH_SYSTEM_PROMPTS_BY_DATASET = {
    "ws": WS_QWEN_SYSTEM_PROMPT_ZH,
}

_QWEN_ZH_MULTI_SYSTEM_PROMPTS_BY_DATASET = {
    "ws": WS_QWEN_SYSTEM_PROMPT_MULTI_ZH,
}

_NATIVE_SYSTEM_PROMPTS_BY_DATASET = {
    "ws": WS_NATIVE_SYSTEM_PROMPT,
    "hle": HLE_NATIVE_SYSTEM_PROMPT,
}

_NATIVE_ZH_SYSTEM_PROMPTS_BY_DATASET = {
    "ws": WS_NATIVE_SYSTEM_PROMPT_ZH,
}

_NATIVE_MULTI_SYSTEM_PROMPTS_BY_DATASET = {
    "ws": WS_NATIVE_MULTI_SYSTEM_PROMPT,
}

_NATIVE_ZH_MULTI_SYSTEM_PROMPTS_BY_DATASET = {
    "ws": WS_NATIVE_MULTI_SYSTEM_PROMPT_ZH,
}


BROWSECOMP_QUERY_TEMPLATE = """
{Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()


HLE_QUERY_TEMPLATE = """
{Question}

Your response should be in the following format:
Explanation: {{your explanation for your answer choice}}
Answer: {{your chosen answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()


def strip_response_format_from_system_prompt(system_prompt: str) -> str:
    """Remove benchmark final-answer format blocks from system prompts.

    BC/BCP/HLE put their required answer schema in the initial user message.
    Some legacy Gizmo system prompts also include that schema; strip it there
    so the template is not split across roles or duplicated.
    """
    lines = str(system_prompt or "").splitlines()
    cleaned_lines: list[str] = []
    idx = 0

    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.lower() == "your response should be in the following format:":
            cursor = idx + 1
            saw_confidence = False

            while cursor < len(lines):
                current = lines[cursor].strip()
                current_lower = current.lower()
                if not current:
                    cursor += 1
                    continue
                if current_lower.startswith(("explanation:", "exact answer:", "answer:")):
                    cursor += 1
                    continue
                if current_lower.startswith("confidence:"):
                    cursor += 1
                    saw_confidence = True
                    break
                break

            if saw_confidence:
                while cursor < len(lines) and not lines[cursor].strip():
                    cursor += 1
                idx = cursor
                continue

        cleaned_lines.append(lines[idx])
        idx += 1

    cleaned = "\n".join(cleaned_lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def clean_benchmark_system_prompt(
    config,
    system_prompt: str,
    *,
    fallback_prompt: str = "",
) -> str:
    dataset = normalize_eval_task_name(config)
    if dataset not in {"bc", "bc_zh", "bcp", "hle"}:
        return system_prompt

    cleaned = strip_response_format_from_system_prompt(system_prompt)
    if cleaned or not fallback_prompt:
        return cleaned
    return strip_response_format_from_system_prompt(fallback_prompt)


def format_initial_user_prompt(config, question: str) -> str:
    dataset = normalize_eval_task_name(config)
    question_text = str(question or "").strip()

    if dataset in {"bc", "bc_zh", "bcp"}:
        return BROWSECOMP_QUERY_TEMPLATE.format(Question=question_text)
    if dataset == "hle":
        return HLE_QUERY_TEMPLATE.format(Question=question_text)
    return question_text


def _eval_task_name(config) -> str:
    return str(getattr(config, "eval_task", "bcp") or "bcp").strip().lower()


def normalize_eval_task_name(config) -> str:
    raw_name = _eval_task_name(config)
    return _DATASET_ALIASES.get(raw_name, raw_name)


def normalize_agent_family(agent_family: str) -> str:
    raw_name = str(agent_family or "qwen").strip().lower()
    normalized = _AGENT_FAMILY_ALIASES.get(raw_name, raw_name)
    if normalized not in {"qwen", "glm", "kimi", "deepseek"}:
        supported = ", ".join(sorted({"qwen", "glm", "kimi", "deepseek"}))
        raise ValueError(
            f"Unsupported agent_family '{agent_family}'. Expected one of: {supported}."
        )
    return normalized


def _is_probably_chinese(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in str(text or ""))


def resolve_prompt_language(
    config,
    *,
    question: str = "",
    item_id: str = "",
    language: Optional[str] = None,
) -> str:
    dataset = normalize_eval_task_name(config)
    if dataset != "ws":
        return "en"

    normalized = str(language or "").strip().lower()
    if normalized in {"zh", "zh-cn", "zh_cn", "chinese"}:
        return "zh"
    if normalized in {"en", "en-us", "en_us", "english"}:
        return "en"

    normalized_id = str(item_id or "").strip().lower()
    if normalized_id.startswith("ws_zh_") or "_zh_" in normalized_id:
        return "zh"
    if normalized_id.startswith("ws_en_") or "_en_" in normalized_id:
        return "en"

    if _is_probably_chinese(question):
        return "zh"

    return "en"


def select_qwen_system_prompt(
    config,
    *,
    question: str = "",
    item_id: str = "",
    language: Optional[str] = None,
) -> str:
    dataset = normalize_eval_task_name(config)
    prompt_language = resolve_prompt_language(
        config,
        question=question,
        item_id=item_id,
        language=language,
    )
    if prompt_language == "zh":
        return _QWEN_ZH_SYSTEM_PROMPTS_BY_DATASET.get(
            dataset,
            _QWEN_SYSTEM_PROMPTS_BY_DATASET.get(dataset, QWEN_SYSTEM_PROMPT),
    )
    return _QWEN_SYSTEM_PROMPTS_BY_DATASET.get(dataset, QWEN_SYSTEM_PROMPT)


def select_native_system_prompt(
    config,
    *,
    base_prompt: str,
    question: str = "",
    item_id: str = "",
    language: Optional[str] = None,
) -> str:
    dataset = normalize_eval_task_name(config)
    prompt_language = resolve_prompt_language(
        config,
        question=question,
        item_id=item_id,
        language=language,
    )
    if prompt_language == "zh":
        return _NATIVE_ZH_SYSTEM_PROMPTS_BY_DATASET.get(
            dataset,
            _NATIVE_SYSTEM_PROMPTS_BY_DATASET.get(dataset, base_prompt),
        )
    return _NATIVE_SYSTEM_PROMPTS_BY_DATASET.get(dataset, base_prompt)


def select_system_prompt(
    config,
    agent_family: str,
    *,
    question: str = "",
    item_id: str = "",
    language: Optional[str] = None,
) -> str:
    family = normalize_agent_family(agent_family)
    dataset = normalize_eval_task_name(config)
    if family == "qwen":
        return clean_benchmark_system_prompt(
            config,
            select_qwen_system_prompt(
                config,
                question=question,
                item_id=item_id,
                language=language,
            ),
            fallback_prompt=QWEN_SYSTEM_PROMPT,
        )
    if family == "kimi" and dataset == "hle":
        return clean_benchmark_system_prompt(
            config,
            build_hle_kimi_system_prompt(),
            fallback_prompt=KIMI_SYSTEM_PROMPT,
        )

    native_base_prompts = {
        "glm": GLM_SYSTEM_PROMPT,
        "kimi": KIMI_SYSTEM_PROMPT,
        "deepseek": DEEPSEEK_SYSTEM_PROMPT,
    }
    base_prompt = native_base_prompts.get(family, KIMI_SYSTEM_PROMPT)
    return clean_benchmark_system_prompt(
        config,
        select_native_system_prompt(
            config,
            base_prompt=base_prompt,
            question=question,
            item_id=item_id,
            language=language,
        ),
        fallback_prompt=base_prompt,
    )


def select_qwen_multi_system_prompt(
    config,
    *,
    question: str = "",
    item_id: str = "",
    language: Optional[str] = None,
) -> str:
    dataset = normalize_eval_task_name(config)
    prompt_language = resolve_prompt_language(
        config,
        question=question,
        item_id=item_id,
        language=language,
    )
    if prompt_language == "zh":
        return _QWEN_ZH_MULTI_SYSTEM_PROMPTS_BY_DATASET.get(
            dataset,
            _QWEN_MULTI_SYSTEM_PROMPTS_BY_DATASET.get(
                dataset,
                QWEN_SYSTEM_PROMPT_MULTI,
            ),
        )
    return _QWEN_MULTI_SYSTEM_PROMPTS_BY_DATASET.get(
        dataset,
        QWEN_SYSTEM_PROMPT_MULTI,
    )


def select_native_multi_system_prompt(
    config,
    *,
    base_prompt: str,
    question: str = "",
    item_id: str = "",
    language: Optional[str] = None,
) -> str:
    dataset = normalize_eval_task_name(config)
    prompt_language = resolve_prompt_language(
        config,
        question=question,
        item_id=item_id,
        language=language,
    )
    if prompt_language == "zh":
        return _NATIVE_ZH_MULTI_SYSTEM_PROMPTS_BY_DATASET.get(
            dataset,
            _NATIVE_MULTI_SYSTEM_PROMPTS_BY_DATASET.get(dataset, base_prompt),
        )
    return _NATIVE_MULTI_SYSTEM_PROMPTS_BY_DATASET.get(dataset, base_prompt)


def select_multi_system_prompt(
    config,
    agent_family: str,
    *,
    question: str = "",
    item_id: str = "",
    language: Optional[str] = None,
) -> str:
    family = normalize_agent_family(agent_family)
    if family == "qwen":
        return clean_benchmark_system_prompt(
            config,
            select_qwen_multi_system_prompt(
                config,
                question=question,
                item_id=item_id,
                language=language,
            ),
            fallback_prompt=QWEN_SYSTEM_PROMPT_MULTI,
        )

    dataset = normalize_eval_task_name(config)
    if family == "kimi" and dataset == "hle":
        return clean_benchmark_system_prompt(
            config,
            build_hle_kimi_system_prompt(),
            fallback_prompt=KIMI_SYSTEM_PROMPT,
        )

    native_base_prompts = {
        "glm": GLM_SYSTEM_PROMPT,
        "kimi": KIMI_SYSTEM_PROMPT,
        "deepseek": DEEPSEEK_SYSTEM_PROMPT,
    }
    base_prompt = native_base_prompts.get(family, KIMI_SYSTEM_PROMPT)
    return clean_benchmark_system_prompt(
        config,
        select_native_multi_system_prompt(
            config,
            base_prompt=base_prompt,
            question=question,
            item_id=item_id,
            language=language,
        ),
        fallback_prompt=base_prompt,
    )


def is_online_searcher(corpus_searcher: CorpusSearcher) -> bool:
    from gizmo_runtime.tools.search_tool import SearchTool

    return isinstance(corpus_searcher, SearchTool)


def default_llm_max_tokens_for_searcher(corpus_searcher: CorpusSearcher):
    return 8192 if is_online_searcher(corpus_searcher) else None


def resolve_reasoning_output_max_tokens(
    config,
    corpus_searcher: CorpusSearcher,
    auto_default: Optional[Union[int, Callable[[CorpusSearcher], Optional[int]]]] = None,
) -> Optional[int]:
    configured = getattr(config, "reasoning_output_max_tokens", None)
    if configured is not None:
        return int(configured)

    if auto_default is None:
        return None
    if callable(auto_default):
        return auto_default(corpus_searcher)
    return int(auto_default)


def resolve_context_window_tokens(
    config,
    llm_output_max_tokens: Optional[int],
    *,
    default_context_window_tokens: int = 64 * 1024,
) -> int:
    configured = getattr(config, "context_window_tokens", None)
    if configured is not None and int(configured) > 0:
        return int(configured)

    token_limit = int(getattr(config, "max_tokens", default_context_window_tokens))
    output_reserve = int(llm_output_max_tokens or 0)
    if output_reserve > 0 and output_reserve < token_limit:
        return token_limit - output_reserve
    return token_limit


def resolve_context_management_tokens(
    config,
    default_context_management_tokens: int = 64 * 1024,
) -> int:
    configured = getattr(config, "context_management_tokens", None)
    if configured is not None:
        return int(configured)
    return int(default_context_management_tokens)


def install_hard_context_window_guard(
    agent,
    *,
    context_window_tokens: int,
    encoder=None,
    include_native_fields: bool = True,
    label: str = "HardContextWindow",
) -> None:
    token_limit = max(0, int(context_window_tokens or 0))
    if token_limit <= 0:
        return
    if encoder is None and tiktoken is not None:
        encoder = tiktoken.get_encoding("cl100k_base")

    from gizmo_runtime.agents.base_agent import ContextManager

    class _HardContextWindowGuard(ContextManager):
        def __init__(self) -> None:
            self._triggered = False

        def reset(self) -> None:
            self._triggered = False

        def process(self, messages: list[dict], state) -> list[dict]:
            if self._triggered or getattr(agent, "_force_final_answer_once", False):
                return messages

            total = count_messages_for_budget(
                messages,
                encoder,
                include_native_fields=include_native_fields,
            )
            if total < token_limit:
                return messages

            self._triggered = True
            print(
                f"[{label}] {total} tokens >= hard limit {token_limit}; "
                "forcing one final answer without tool calls."
            )
            agent.request_final_answer_once(
                "token_budget",
                prompt=(
                    "The conversation has reached the configured context window. "
                    "Provide your best final answer now based only on what is already "
                    "available. Do not call any tools."
                ),
            )
            return messages

    agent.use(_HardContextWindowGuard())


def uses_hle_extra_tools(config) -> bool:
    return normalize_eval_task_name(config) == "hle"


def build_visit_tool(
    config,
    corpus_searcher: CorpusSearcher,
    api_key: str,
    base_url: str,
    model: str,
):
    from gizmo_runtime.tools.local_search_tool import LocalSearchTool
    from gizmo_runtime.tools.local_visit_tool import LocalVisitTool
    from gizmo_runtime.tools.search_tool import SearchTool
    from gizmo_runtime.tools.visit_tool import VisitTool

    visit_api_key = getattr(config, "auxiliary_model_api_key", None) or api_key
    visit_base_url = getattr(config, "auxiliary_model_base_url", None) or base_url
    visit_model = getattr(config, "auxiliary_model", None) or model

    if isinstance(corpus_searcher, LocalSearchTool):
        return LocalVisitTool(
            llm_api_key=visit_api_key,
            llm_base_url=visit_base_url,
            llm_model=visit_model,
            search_tool=corpus_searcher,
        )

    if isinstance(corpus_searcher, SearchTool):
        jina_api_key = getattr(config, "jina_api_key", "") or ""
        if not jina_api_key:
            raise ValueError(
                "config.jina_api_key is required when corpus_searcher is a SearchTool."
            )
        visit_max_content_tokens = int(
            getattr(config, "visit_max_content_tokens", 95_000) or 95_000
        )
        return VisitTool(
            jina_api_key=jina_api_key,
            llm_api_key=visit_api_key,
            llm_base_url=visit_base_url,
            llm_model=visit_model,
            max_content_tokens=visit_max_content_tokens,
            jina_timeout=float(getattr(config, "jina_timeout", 180.0) or 180.0),
        )

    raise TypeError(
        "corpus_searcher must be an instance of LocalSearchTool or SearchTool."
    )
