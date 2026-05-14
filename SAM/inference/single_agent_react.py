"""
single_agent_react.py — Shared single-agent ReAct pipeline for Gizmo backends.

Supports:
  - QwenAgent (native OpenAI-compatible tool calling)
  - GLMAgent (native OpenAI-compatible tool calling)
  - KimiAgent (native OpenAI-compatible tool calling)
  - DeepSeekAgent (native OpenAI-compatible tool calling)

Tool stack:
  - LocalSearchTool + LocalVisitTool for BCP-style local-corpus runs
  - SearchTool + VisitTool for BC/WS-style online-tool runs
  - SearchTool + GoogleScholarTool + VisitTool + PythonTool for HLE runs
"""

import os
import time
from typing import Dict, Optional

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
    resolve_context_window_tokens,
    resolve_reasoning_output_max_tokens,
    select_system_prompt,
    uses_hle_extra_tools,
)
from aggagent_trajectory import AggAgentTrajectoryRecorder, aggagent_trajectory_path


def run_react_agent(
    question: str,
    answer: str = "",
    config=None,
    corpus_searcher: Optional[CorpusSearcher] = None,
    item_id: str = "",
    language: Optional[str] = None,
    log_dir: Optional[str] = None,
    log_name: str = "trajectory",
    agent_family: Optional[str] = None,
) -> Dict:
    """Run a Gizmo ReAct agent with Qwen / GLM / Kimi / DeepSeek backends."""
    if corpus_searcher is None:
        raise ValueError(
            "corpus_searcher (a LocalSearchTool or SearchTool instance) is required "
            "for this pipeline."
        )

    resolved_family = normalize_agent_family(
        agent_family or getattr(config, "agent_family", "qwen")
    )
    from gizmo_runtime.agents.base_agent import LLMConfig
    from gizmo_runtime.agents.deepseek_agent import DeepSeekAgent
    from gizmo_runtime.agents.glm_agent import GLMAgent
    from gizmo_runtime.agents.kimi_agent import KimiAgent
    from gizmo_runtime.agents.qwen_agent import QwenAgent
    from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool
    from gizmo_runtime.tools.python_tool import PythonTool

    agent_classes = {
        "qwen": QwenAgent,
        "glm": GLMAgent,
        "kimi": KimiAgent,
        "deepseek": DeepSeekAgent,
    }
    agent_cls = agent_classes[resolved_family]

    process_start_time = time.time()

    gen_cfg: dict = dict(getattr(config, "llm_generate_cfg", {}) or {})
    reasoning_output_max_tokens = resolve_reasoning_output_max_tokens(
        config,
        corpus_searcher,
    )
    llm_config = LLMConfig(
        max_tokens=gen_cfg.get("max_tokens", reasoning_output_max_tokens),
        temperature=gen_cfg.get("temperature"),
        top_p=gen_cfg.get("top_p"),
        seed=gen_cfg.get("seed"),
        timeout=float(getattr(config, "llm_timeout", 120.0)),
        stream=getattr(config, "llm_stream", None),
        enable_thinking=bool(getattr(config, "enable_thinking", False)),
        reasoning_effort=getattr(config, "reasoning_effort", None) or None,
    )

    api_key = getattr(config, "reasoning_model_api_key", "EMPTY") or "EMPTY"
    base_url = getattr(config, "reasoning_model_base_url", "")
    model = getattr(config, "reasoning_model", "")
    if resolved_family == "deepseek" and (not model or not base_url):
        raise ValueError(
            "DeepSeek runs require explicit reasoning_model and "
            "reasoning_model_base_url. Set REASONING_MODEL and "
            "REASONING_MODEL_BASE_URL, or pass --reasoning_model and "
            "--reasoning_model_base_url."
        )

    visit_tool = build_visit_tool(
        config=config,
        corpus_searcher=corpus_searcher,
        api_key=api_key,
        base_url=base_url,
        model=model,
    )
    use_hle_extra_tools = uses_hle_extra_tools(config)

    tools = [corpus_searcher]
    if use_hle_extra_tools:
        tools.append(
            GoogleScholarTool(
                api_key=getattr(config, "scholar_api_key", "") or None,
            )
        )
    tools.append(visit_tool)
    if use_hle_extra_tools:
        tools.append(PythonTool())

    system_prompt = select_system_prompt(
        config,
        resolved_family,
        question=question,
        item_id=item_id,
        language=language,
    )
    max_input_tokens = resolve_context_window_tokens(
        config,
        llm_config.max_tokens,
    )

    agent = agent_cls(
        model=model,
        api_key=api_key,
        base_url=base_url,
        system_prompt=system_prompt,
        tools=tools,
        max_steps=getattr(config, "max_llm_call_per_run", 200),
        max_time_seconds=getattr(config, "max_time_seconds", None),
        llm_config=llm_config,
    )
    initial_user_prompt = format_initial_user_prompt(config, question)
    aggagent_recorder = AggAgentTrajectoryRecorder(
        question=question,
        answer=answer,
        system_prompt=agent.system_prompt,
        metadata={
            "format": "aggagent_openai_messages",
            "agent_family": resolved_family,
            "model": model,
            "base_url": base_url,
            "item_id": item_id,
            "language": language,
        },
    ).attach(agent)

    _enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
    install_hard_context_window_guard(
        agent,
        context_window_tokens=max_input_tokens,
        encoder=_enc,
        include_native_fields=True,
    )
    agent.run(initial_user_prompt)

    prediction = "No answer found."
    termination = "no answer found"

    if agent.trajectory:
        last_step = agent.trajectory[-1]
        if last_step.final_content:
            prediction = last_step.final_content
            termination = "answer (final assistant response)"

    final_messages = [
        {"role": "system", "content": agent.system_prompt},
        *agent.messages,
    ]

    total_process_time = time.time() - process_start_time

    aggagent_log_path = ""
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        agent.save_trajectory(os.path.join(log_dir, f"{log_name}.json"))
        aggagent_log_path = aggagent_recorder.save(
            aggagent_trajectory_path(log_dir, log_name),
            item_id=item_id,
            prediction=prediction,
            termination=termination,
            total_process_time=total_process_time,
            total_rounds=agent.state.step,
            tool_call_rounds=agent.state.tool_rounds,
        )

    print(
        f"[Stats] Agent: {agent_cls.__name__}, "
        f"Total rounds: {agent.state.step}, "
        f"Tool call rounds: {agent.state.tool_rounds}, "
        f"Time: {total_process_time:.1f}s"
    )

    return {
        "question": question,
        "answer": answer,
        "messages": final_messages,
        "prediction": prediction,
        "termination": termination,
        "token_count": 0,
        "total_process_time": total_process_time,
        "total_rounds": agent.state.step,
        "tool_call_rounds": agent.state.tool_rounds,
        "aggagent_trajectory_path": aggagent_log_path,
    }
