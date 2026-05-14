from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Optional

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional runtime dependency
    tiktoken = None

from agent_tool_utils import (
    CorpusSearcher,
    build_visit_tool,
    format_initial_user_prompt,
    install_hard_context_window_guard,
    normalize_agent_family,
    resolve_reasoning_output_max_tokens,
    select_multi_system_prompt,
    uses_hle_extra_tools,
)
from multi_agent_config import Configuration
from gizmo_runtime.agents.base_agent import LLMConfig


@dataclass(frozen=True)
class AgentRunSpec:
    role: str
    family: str
    model: str
    base_url: str
    api_key: str


def _split_csv_values(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _agent_spec_for_index(spec: AgentRunSpec, index: int) -> AgentRunSpec:
    base_urls = _split_csv_values(spec.base_url)
    api_keys = _split_csv_values(spec.api_key)
    if len(base_urls) <= 1 and len(api_keys) <= 1:
        return spec

    base_url = base_urls[index % len(base_urls)] if base_urls else spec.base_url
    api_key = api_keys[index % len(api_keys)] if len(api_keys) > 1 else spec.api_key
    return AgentRunSpec(
        role=spec.role,
        family=spec.family,
        model=spec.model,
        base_url=base_url,
        api_key=api_key,
    )


def _agent_classes() -> dict[str, type]:
    from gizmo_runtime.agents.deepseek_agent import DeepSeekAgent
    from gizmo_runtime.agents.glm_agent import GLMAgent
    from gizmo_runtime.agents.kimi_agent import KimiAgent
    from gizmo_runtime.agents.qwen_agent import QwenAgent

    return {
        "qwen": QwenAgent,
        "glm": GLMAgent,
        "kimi": KimiAgent,
        "deepseek": DeepSeekAgent,
    }


def _resolve_role_spec(config: Configuration, role: str) -> AgentRunSpec:
    if role not in {"meta", "sub"}:
        raise ValueError(f"Unknown multi-agent role: {role}")

    family = getattr(config, f"{role}_agent_family", "") or config.agent_family
    model = getattr(config, f"{role}_reasoning_model", "") or config.reasoning_model
    base_url = (
        getattr(config, f"{role}_reasoning_model_base_url", "")
        or config.reasoning_model_base_url
    )
    api_key = (
        getattr(config, f"{role}_reasoning_model_api_key", "")
        or config.reasoning_model_api_key
        or "EMPTY"
    )

    family = normalize_agent_family(family)
    if family == "deepseek" and (not model or not base_url):
        raise ValueError(
            f"{role} DeepSeek runs require explicit model and base URL. "
            "Set the role-specific reasoning args or the default reasoning args."
        )
    if not model:
        raise ValueError(f"{role} agent is missing --reasoning_model.")
    if not base_url:
        raise ValueError(f"{role} agent is missing --reasoning_model_base_url.")

    return AgentRunSpec(
        role=role,
        family=family,
        model=model,
        base_url=base_url,
        api_key=api_key,
    )


def _clone_config_for_role(
    config: Configuration,
    spec: AgentRunSpec,
    *,
    output_max_tokens: Optional[int],
    max_llm_calls: int,
    context_window_tokens: int,
) -> Configuration:
    role_config = copy.copy(config)
    role_config.agent_family = spec.family
    role_config.reasoning_model = spec.model
    role_config.reasoning_model_base_url = spec.base_url
    role_config.reasoning_model_api_key = spec.api_key
    role_config.reasoning_output_max_tokens = output_max_tokens
    role_config.max_llm_call_per_run = max_llm_calls
    role_config.context_window_tokens = context_window_tokens
    return role_config


def _build_llm_config(
    config: Configuration,
    *,
    output_max_tokens: Optional[int],
) -> LLMConfig:
    gen_cfg: dict[str, Any] = dict(getattr(config, "llm_generate_cfg", {}) or {})
    return LLMConfig(
        max_tokens=gen_cfg.get("max_tokens", output_max_tokens),
        temperature=gen_cfg.get("temperature"),
        top_p=gen_cfg.get("top_p"),
        seed=gen_cfg.get("seed"),
        timeout=float(getattr(config, "llm_timeout", 120.0)),
        stream=getattr(config, "llm_stream", None),
        enable_thinking=bool(getattr(config, "enable_thinking", False)),
        reasoning_effort=getattr(config, "reasoning_effort", None) or None,
    )


def _new_agent(
    *,
    spec: AgentRunSpec,
    system_prompt: str,
    tools: list,
    max_steps: int,
    max_time_seconds: Optional[float],
    llm_config: LLMConfig,
):
    agent_cls = _agent_classes()[spec.family]
    return agent_cls(
        model=spec.model,
        api_key=spec.api_key,
        base_url=spec.base_url,
        system_prompt=system_prompt,
        tools=tools,
        max_steps=max(1, int(max_steps or 1)),
        max_time_seconds=max_time_seconds,
        llm_config=llm_config,
    )


def _messages_for_agent(agent) -> list[dict]:
    return [{"role": "system", "content": agent.system_prompt}, *agent.messages]


def _serialize_trajectory(agent) -> list[dict]:
    serialized = []
    for step in getattr(agent, "trajectory", []) or []:
        payload = asdict(step)
        payload["tool_calls"] = [
            {
                "name": tool_call["name"] if isinstance(tool_call, dict) else tool_call.name,
                "args": tool_call["args"] if isinstance(tool_call, dict) else tool_call.args,
                "result": tool_call["result"] if isinstance(tool_call, dict) else tool_call.result,
            }
            for tool_call in payload.get("tool_calls", [])
        ]
        serialized.append(payload)
    return serialized


def _extract_final_content(agent) -> tuple[str, str]:
    if getattr(agent, "trajectory", None):
        last_step = agent.trajectory[-1]
        if getattr(last_step, "final_content", ""):
            return last_step.final_content, "answer (final assistant response)"
    return "No answer found.", "no answer found"


def _save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _truncate_text_tokens(text: str, max_tokens: int) -> str:
    text = str(text or "")
    if max_tokens <= 0:
        return text
    if tiktoken is None:
        words = text.split()
        if len(words) <= max_tokens:
            return text
        return " ".join(words[:max_tokens]) + "\n\n[truncated]"

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return enc.decode(tokens[:max_tokens]) + "\n\n[truncated]"


def _run_meta_call(
    *,
    config: Configuration,
    spec: AgentRunSpec,
    prompt: str,
    system_prompt: str,
    log_path: Optional[str],
    phase: str,
    tools: Optional[list] = None,
) -> dict:
    output_max_tokens = (
        config.meta_reasoning_output_max_tokens
        if config.meta_reasoning_output_max_tokens is not None
        else config.reasoning_output_max_tokens
    )
    context_window_tokens = (
        config.meta_context_window_tokens
        if int(config.meta_context_window_tokens or 0) > 0
        else config.context_window_tokens
    )
    meta_config = _clone_config_for_role(
        config,
        spec,
        output_max_tokens=output_max_tokens,
        max_llm_calls=config.meta_max_llm_call_per_run,
        context_window_tokens=context_window_tokens,
    )
    agent = _new_agent(
        spec=spec,
        system_prompt=system_prompt,
        tools=list(tools or []),
        max_steps=meta_config.max_llm_call_per_run,
        max_time_seconds=float(getattr(config, "max_time_seconds", 0) or 0) or None,
        llm_config=_build_llm_config(meta_config, output_max_tokens=output_max_tokens),
    )

    enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
    install_hard_context_window_guard(
        agent,
        context_window_tokens=context_window_tokens,
        encoder=enc,
        include_native_fields=True,
        label=f"naive_multi_agent_meta/{phase}",
    )

    started = time.time()
    agent.run(prompt)
    elapsed = time.time() - started
    prediction, termination = _extract_final_content(agent)
    messages = _messages_for_agent(agent)

    trajectory_path = ""
    if log_path:
        agent.save_trajectory(log_path)
        trajectory_path = log_path

    return {
        "role": "meta",
        "phase": phase,
        "agent_family": spec.family,
        "reasoning_model": spec.model,
        "reasoning_model_base_url": spec.base_url,
        "messages": messages,
        "trajectory": _serialize_trajectory(agent),
        "prediction": prediction,
        "termination": termination,
        "rounds": getattr(agent.state, "step", 0),
        "tool_call_rounds": getattr(agent.state, "tool_rounds", 0),
        "total_process_time": elapsed,
        "trajectory_path": trajectory_path,
    }


def _extract_json_payload(text: str) -> Any:
    text = str(text or "").strip()
    if not text:
        raise ValueError("empty decomposition")

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1).strip()] if fenced else []
    candidates.append(text)

    array_match = re.search(r"(\[\s*\{.*\}\s*\])", text, flags=re.DOTALL)
    if array_match:
        candidates.append(array_match.group(1))
    object_match = re.search(r"(\{\s*\".*\}\s*)", text, flags=re.DOTALL)
    if object_match:
        candidates.append(object_match.group(1))

    last_error: Optional[Exception] = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception as exc:
            last_error = exc
    raise ValueError(f"could not parse JSON decomposition: {last_error}")


def _normalize_tasks(payload: Any, *, num_subagents: int, question: str) -> list[dict]:
    if isinstance(payload, dict):
        for key in ("tasks", "subtasks", "agents"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break

    tasks: list[dict] = []
    if isinstance(payload, list):
        for idx, item in enumerate(payload):
            if isinstance(item, dict):
                task = (
                    item.get("task")
                    or item.get("subtask")
                    or item.get("description")
                    or item.get("question")
                    or item.get("goal")
                    or ""
                )
                title = item.get("title") or item.get("name") or f"Subtask {idx + 1}"
            else:
                task = str(item)
                title = f"Subtask {idx + 1}"
            if str(task).strip():
                tasks.append({"id": idx, "title": str(title).strip(), "task": str(task).strip()})

    if len(tasks) >= num_subagents:
        return tasks[:num_subagents]

    fallback_focuses = [
        "Find primary evidence and authoritative sources relevant to the whole question.",
        "Search for complementary sources, edge cases, and conflicting evidence.",
        "Verify the likely answer and gather details needed for the required output format.",
    ]
    while len(tasks) < num_subagents:
        idx = len(tasks)
        focus = fallback_focuses[idx % len(fallback_focuses)]
        tasks.append(
            {
                "id": idx,
                "title": f"Fallback Subtask {idx + 1}",
                "task": f"{focus}\n\nOriginal question:\n{question}",
            }
        )
    return tasks


def _build_decomposition_prompt(config: Configuration, question: str, language: Optional[str]) -> str:
    language_hint = f"\nLanguage: {language}" if language else ""
    return f"""
You are the meta-agent for a parallel research team. This is only the planning
phase, not the benchmark final-answer phase.
Split the benchmark question into exactly {int(config.num_subagents)} complementary subproblems for independent subagents.

Output contract:
- Return a raw JSON array only. Do not use Markdown fences.
- The response must start with "[" and end with "]".
- Each array item must be an object with exactly these keys: "title" and "task".
- Do not include Explanation, Exact Answer, Confidence, or any final-answer format.

Requirements:
- Each task must be self-contained and include enough original constraints for a search agent to work without seeing your hidden reasoning.
- The tasks must divide the original problem into different useful pieces, not restate the entire question with different wording.
- Choose the decomposition that best fits the question: separate constraints, entities, dates, sources, relationship chains, timelines, clue clusters, or answer attributes as appropriate.
- Each task must have a clear deliverable the final meta-agent can combine, such as candidate facts, source evidence, extracted attributes, resolved clue chains, or contradictions.
- It is fine for all tasks to share the original question as context, but each subagent should prioritize its assigned subproblem and produce a focused report.
- Do not force any fixed role template; choose task boundaries from the question itself.
- Do not solve the benchmark question.

Benchmark: {config.eval_task}{language_hint}
Original benchmark question:
{question}
""".strip()


def _build_subagent_prompt(
    config: Configuration,
    *,
    question: str,
    task: dict,
    subagent_idx: int,
) -> str:
    title = task.get("title") or f"Subtask {subagent_idx + 1}"
    task_text = task.get("task") or ""
    return f"""
You are SearchAgent-{subagent_idx + 1} in a {int(config.num_subagents)}-agent parallel research baseline.
Your job is to complete only your assigned investigation, not to solve the
whole benchmark question by yourself.

Original benchmark question:
{question}

Your assigned investigation:
Title: {title}
Task: {task_text}

Operating rules:
- Solve your assigned subproblem thoroughly. Use the original benchmark question as context for constraints and names.
- Prioritize the deliverable requested by your assigned investigation.
- Do not let adjacent subproblems dominate your work. If you find useful facts outside your assigned lane, include them briefly as handoff notes.
- Do not try to produce the final benchmark answer unless your assigned subproblem explicitly requires it.

Use the available benchmark tools thoroughly for your assigned direction. Return a concise evidence-backed report that includes:
- the conclusion or partial answer for your assigned subproblem;
- useful sources, URLs, or tool evidence when available;
- candidate facts, extracted attributes, relationships, timelines, or contradictions relevant to your subproblem;
- explicit uncertainty and what the meta-agent should combine with other reports.
""".strip()


def _build_synthesis_prompt(
    config: Configuration,
    *,
    question: str,
    decomposition: list[dict],
    subagent_results: list[dict],
) -> str:
    benchmark_prompt = format_initial_user_prompt(config, question)
    report_max_tokens = int(getattr(config, "subagent_report_max_tokens", 8192) or 8192)

    rendered_reports = []
    for result in sorted(subagent_results, key=lambda item: int(item.get("subagent_id", 0))):
        sid = int(result.get("subagent_id", 0))
        task = decomposition[sid] if sid < len(decomposition) else {}
        report = result.get("prediction", "") or result.get("error", "") or "No report."
        report = _truncate_text_tokens(report, report_max_tokens)
        rendered_reports.append(
            "\n".join(
                [
                    f"## SearchAgent-{sid + 1}",
                    f"Assigned task: {task.get('title', '')}",
                    str(task.get("task", "")).strip(),
                    "",
                    "Report:",
                    report,
                    "",
                    f"Termination: {result.get('termination', '')}",
                ]
            ).strip()
        )

    reports_text = "\n\n".join(rendered_reports)
    return f"""
You are the naive_multi_agent meta-agent. This is the final synthesis phase.
Combine the complementary subagent reports into the final benchmark answer.
You may use the available benchmark tools to fill gaps, resolve conflicts, or
verify important evidence before producing the final answer.

Original benchmark prompt:
{benchmark_prompt}

Subagent reports:
{reports_text}

Instructions:
- Treat each subagent report as evidence for its assigned subproblem.
- First align the subproblem conclusions, constraints, and sources across reports, then infer the final requested answer.
- Resolve disagreements using the strongest evidence in the reports.
- If the reports leave a critical gap or conflict, use tools to research that specific missing piece instead of redoing every subagent's work.
- Do not invent sources or facts not supported by the reports or the original question.
- Produce only the final answer for the benchmark in the required format.
""".strip()


def _build_subagent_tools(
    *,
    config: Configuration,
    corpus_searcher: CorpusSearcher,
    spec: AgentRunSpec,
) -> list:
    from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool
    from gizmo_runtime.tools.python_tool import PythonTool

    visit_tool = build_visit_tool(
        config=config,
        corpus_searcher=corpus_searcher,
        api_key=spec.api_key,
        base_url=spec.base_url,
        model=spec.model,
    )
    tools = [corpus_searcher]
    if uses_hle_extra_tools(config):
        tools.append(GoogleScholarTool(api_key=getattr(config, "scholar_api_key", "") or None))
    tools.append(visit_tool)
    if uses_hle_extra_tools(config):
        tools.append(PythonTool())
    return tools


def _run_subagent(
    *,
    config: Configuration,
    sub_spec: AgentRunSpec,
    corpus_searcher: CorpusSearcher,
    question: str,
    answer: str,
    task: dict,
    item_id: str,
    language: Optional[str],
    subagent_idx: int,
    log_dir: Optional[str],
    log_name: str,
) -> dict:
    del answer  # Kept in the signature for future per-agent judging/logging symmetry.
    started = time.time()
    sub_spec = _agent_spec_for_index(sub_spec, subagent_idx)
    output_max_tokens = (
        config.sub_reasoning_output_max_tokens
        if config.sub_reasoning_output_max_tokens is not None
        else config.reasoning_output_max_tokens
    )
    sub_context_window_tokens = (
        config.sub_context_window_tokens
        if int(config.sub_context_window_tokens or 0) > 0
        else config.context_window_tokens
    )
    sub_max_llm_calls = (
        config.sub_max_llm_call_per_run
        if int(config.sub_max_llm_call_per_run or 0) > 0
        else config.max_llm_call_per_run
    )
    role_config = _clone_config_for_role(
        config,
        sub_spec,
        output_max_tokens=output_max_tokens,
        max_llm_calls=sub_max_llm_calls,
        context_window_tokens=sub_context_window_tokens,
    )
    resolved_output_max_tokens = resolve_reasoning_output_max_tokens(
        role_config,
        corpus_searcher,
    )

    system_prompt = select_multi_system_prompt(
        role_config,
        sub_spec.family,
        question=question,
        item_id=item_id,
        language=language,
    )
    tools = _build_subagent_tools(
        config=role_config,
        corpus_searcher=corpus_searcher,
        spec=sub_spec,
    )
    agent = _new_agent(
        spec=sub_spec,
        system_prompt=system_prompt,
        tools=tools,
        max_steps=sub_max_llm_calls,
        max_time_seconds=float(getattr(config, "max_time_seconds", 0) or 0) or None,
        llm_config=_build_llm_config(
            role_config,
            output_max_tokens=resolved_output_max_tokens,
        ),
    )

    enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
    install_hard_context_window_guard(
        agent,
        context_window_tokens=sub_context_window_tokens,
        encoder=enc,
        include_native_fields=True,
        label=f"naive_multi_agent_subagent_{subagent_idx + 1}",
    )

    prompt = _build_subagent_prompt(
        role_config,
        question=question,
        task=task,
        subagent_idx=subagent_idx,
    )
    agent.run(prompt)

    prediction, termination = _extract_final_content(agent)
    elapsed = time.time() - started
    trajectory_path = ""
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        trajectory_path = os.path.join(log_dir, f"{log_name}_subagent{subagent_idx + 1}.json")
        agent.save_trajectory(trajectory_path)

    print(
        f"[naive_multi_agent] SearchAgent-{subagent_idx + 1}: "
        f"rounds={agent.state.step}, tool_rounds={agent.state.tool_rounds}, "
        f"time={elapsed:.1f}s"
    )
    return {
        "subagent_id": subagent_idx,
        "name": f"SearchAgent-{subagent_idx + 1}",
        "agent_family": sub_spec.family,
        "reasoning_model": sub_spec.model,
        "reasoning_model_base_url": sub_spec.base_url,
        "assigned_task": task,
        "messages": _messages_for_agent(agent),
        "trajectory": _serialize_trajectory(agent),
        "prediction": prediction,
        "termination": termination,
        "token_count": 0,
        "rounds": getattr(agent.state, "step", 0),
        "tool_call_rounds": getattr(agent.state, "tool_rounds", 0),
        "total_process_time": elapsed,
        "trajectory_path": trajectory_path,
    }


def _subagent_error_result(
    *,
    sub_spec: AgentRunSpec,
    task: dict,
    subagent_idx: int,
    exc: Exception,
) -> dict:
    return {
        "subagent_id": subagent_idx,
        "name": f"SearchAgent-{subagent_idx + 1}",
        "agent_family": sub_spec.family,
        "reasoning_model": sub_spec.model,
        "reasoning_model_base_url": sub_spec.base_url,
        "assigned_task": task,
        "messages": [],
        "trajectory": [],
        "prediction": "",
        "termination": f"error: {exc}",
        "token_count": 0,
        "rounds": 0,
        "tool_call_rounds": 0,
        "total_process_time": 0.0,
        "trajectory_path": "",
        "error": str(exc),
    }


def run_naive_multi_agent(
    *,
    question: str,
    answer: str = "",
    config: Configuration,
    corpus_searcher: CorpusSearcher,
    item_id: str = "",
    language: Optional[str] = None,
    log_dir: Optional[str] = None,
    log_name: str = "trajectory",
) -> dict:
    if corpus_searcher is None:
        raise ValueError("naive_multi_agent requires a benchmark search tool.")

    num_subagents = int(getattr(config, "num_subagents", 3) or 3)
    if num_subagents < 1 or num_subagents > 3:
        raise ValueError("num_subagents must be between 1 and 3.")

    meta_spec = _resolve_role_spec(config, "meta")
    sub_spec = _resolve_role_spec(config, "sub")
    started = time.time()

    meta_system_prompt = (
        "You are naive_multi_agent's meta-agent. You coordinate parallel search agents: "
        "first decompose the task, then synthesize their evidence into the final "
        "benchmark answer. Be concise, faithful to evidence, and follow requested "
        "output formats exactly."
    )
    decompose_log_path = (
        os.path.join(log_dir, f"{log_name}_meta_decompose.json") if log_dir else None
    )
    decomposition_call = _run_meta_call(
        config=config,
        spec=meta_spec,
        prompt=_build_decomposition_prompt(config, question, language),
        system_prompt=meta_system_prompt,
        log_path=decompose_log_path,
        phase="decompose",
    )

    try:
        raw_tasks = _extract_json_payload(decomposition_call["prediction"])
        decomposition = _normalize_tasks(raw_tasks, num_subagents=num_subagents, question=question)
    except Exception as exc:
        print(f"[naive_multi_agent] Could not parse meta decomposition; using fallback tasks: {exc}")
        decomposition = _normalize_tasks([], num_subagents=num_subagents, question=question)

    subagent_workers = max(1, min(int(config.subagent_workers or num_subagents), num_subagents))
    subagent_results: list[dict] = []
    with ThreadPoolExecutor(max_workers=subagent_workers) as executor:
        futures = {
            executor.submit(
                _run_subagent,
                config=config,
                sub_spec=sub_spec,
                corpus_searcher=corpus_searcher,
                question=question,
                answer=answer,
                task=task,
                item_id=item_id,
                language=language,
                subagent_idx=idx,
                log_dir=log_dir,
                log_name=log_name,
            ): idx
            for idx, task in enumerate(decomposition)
        }
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            try:
                subagent_results.append(future.result())
            except Exception as exc:
                print(f"[naive_multi_agent] SearchAgent-{idx + 1} failed: {exc}")
                subagent_results.append(
                    _subagent_error_result(
                        sub_spec=_agent_spec_for_index(sub_spec, idx),
                        task=decomposition[idx],
                        subagent_idx=idx,
                        exc=exc,
                    )
                )

    subagent_results.sort(key=lambda item: int(item.get("subagent_id", 0)))
    synthesis_log_path = (
        os.path.join(log_dir, f"{log_name}_meta_synthesis.json") if log_dir else None
    )
    synthesis_call = _run_meta_call(
        config=config,
        spec=meta_spec,
        prompt=_build_synthesis_prompt(
            config,
            question=question,
            decomposition=decomposition,
            subagent_results=subagent_results,
        ),
        system_prompt=meta_system_prompt,
        log_path=synthesis_log_path,
        phase="synthesize",
        tools=_build_subagent_tools(
            config=config,
            corpus_searcher=corpus_searcher,
            spec=meta_spec,
        ),
    )

    prediction = synthesis_call["prediction"]
    termination = "answer (meta synthesis)"
    total_process_time = time.time() - started
    total_rounds = (
        int(decomposition_call.get("rounds", 0))
        + int(synthesis_call.get("rounds", 0))
        + sum(int(result.get("rounds", 0)) for result in subagent_results)
    )
    tool_call_rounds = sum(
        int(result.get("tool_call_rounds", 0)) for result in subagent_results
    )

    combined_log_path = ""
    if log_dir:
        combined_log_path = os.path.join(log_dir, f"{log_name}_naive_multi_agent.json")
        _save_json(
            combined_log_path,
            {
                "question": question,
                "answer": answer,
                "item_id": item_id,
                "language": language,
                "meta_spec": asdict(meta_spec),
                "sub_spec": asdict(sub_spec),
                "decomposition": decomposition,
                "meta_decomposition": decomposition_call,
                "subagent_results": subagent_results,
                "meta_synthesis": synthesis_call,
                "prediction": prediction,
                "termination": termination,
                "total_rounds": total_rounds,
                "tool_call_rounds": tool_call_rounds,
                "total_process_time": total_process_time,
            },
        )

    print(
        f"[naive_multi_agent] item={item_id or '<no-id>'} total_rounds={total_rounds}, "
        f"tool_rounds={tool_call_rounds}, time={total_process_time:.1f}s"
    )

    return {
        "question": question,
        "answer": answer,
        "messages": synthesis_call.get("messages", []),
        "prediction": prediction,
        "termination": termination,
        "token_count": 0,
        "total_process_time": total_process_time,
        "total_rounds": total_rounds,
        "tool_call_rounds": tool_call_rounds,
        "decomposition": decomposition,
        "meta_decomposition": decomposition_call,
        "subagent_results": subagent_results,
        "meta_synthesis": synthesis_call,
        "naive_multi_agent_trajectory_path": combined_log_path,
        "aggagent_trajectory_path": combined_log_path,
    }
