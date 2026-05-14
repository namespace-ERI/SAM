from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from types import MethodType
from typing import Optional

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional runtime dependency
    tiktoken = None

from agent_tool_utils import (
    CorpusSearcher,
    format_initial_user_prompt,
    install_hard_context_window_guard,
    resolve_reasoning_output_max_tokens,
    select_multi_system_prompt,
)
from gizmo_runtime.agents.base_agent import ToolCallRecord
from gizmo_runtime.tools.base_tool import BaseTool
from multi_agent_config import Configuration
from naive_multi_agent import (
    AgentRunSpec,
    _agent_spec_for_index,
    _build_llm_config,
    _build_subagent_tools,
    _clone_config_for_role,
    _extract_final_content,
    _messages_for_agent,
    _new_agent,
    _resolve_role_spec,
    _save_json,
    _serialize_trajectory,
)


MAX_SWARM_SUBAGENTS = 3


def _configured_max_subagents(config: Configuration) -> int:
    configured = int(getattr(config, "num_subagents", MAX_SWARM_SUBAGENTS) or MAX_SWARM_SUBAGENTS)
    return max(1, min(configured, MAX_SWARM_SUBAGENTS))


CREATE_SUBAGENT_PARAMETERS = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Unique name for this agent configuration",
        },
        "system_prompt": {
            "type": "string",
            "description": (
                "System prompt defining the agent's role, capabilities, and boundaries"
            ),
        },
    },
    "required": ["name", "system_prompt"],
}


ASSIGN_TASK_PARAMETERS = {
    "type": "object",
    "properties": {
        "agent": {
            "type": "string",
            "description": "Specify which created agent to use.",
        },
        "prompt": {
            "type": "string",
            "description": "The task for the agent to perform",
        },
    },
    "required": ["agent", "prompt"],
}


@dataclass
class CreatedSubagent:
    name: str
    system_prompt: str
    subagent_id: int


class SwarmRuntime:
    def __init__(
        self,
        *,
        config: Configuration,
        sub_spec: AgentRunSpec,
        corpus_searcher: CorpusSearcher,
        question: str,
        answer: str,
        item_id: str,
        language: Optional[str],
        log_dir: Optional[str],
        log_name: str,
        max_subagents: int = MAX_SWARM_SUBAGENTS,
    ) -> None:
        self.config = config
        self.sub_spec = sub_spec
        self.corpus_searcher = corpus_searcher
        self.question = question
        self.answer = answer
        self.item_id = item_id
        self.language = language
        self.log_dir = log_dir
        self.log_name = log_name
        self.max_subagents = max(1, min(int(max_subagents), MAX_SWARM_SUBAGENTS))
        self._lock = threading.Lock()
        self._created: dict[str, CreatedSubagent] = {}
        self._assignment_counter = 0
        self.assignment_results: list[dict] = []

    def create_subagent(self, *, name: str, system_prompt: str) -> str:
        normalized_name = str(name or "").strip()
        if not normalized_name:
            return "[create_subagent] Error: name is required."
        prompt = str(system_prompt or "").strip()
        if not prompt:
            return "[create_subagent] Error: system_prompt is required."

        with self._lock:
            if normalized_name in self._created:
                self._created[normalized_name].system_prompt = prompt
                return (
                    f"[create_subagent] Updated existing subagent '{normalized_name}'. "
                    f"{len(self._created)}/{self.max_subagents} subagents configured."
                )
            if len(self._created) >= self.max_subagents:
                return (
                    f"[create_subagent] Error: maximum of {self.max_subagents} "
                    "subagents has already been created."
                )
            subagent = CreatedSubagent(
                name=normalized_name,
                system_prompt=prompt,
                subagent_id=len(self._created),
            )
            self._created[normalized_name] = subagent

        return (
            f"[create_subagent] Created subagent '{normalized_name}' "
            f"({subagent.subagent_id + 1}/{self.max_subagents})."
        )

    def assign_task(self, *, agent: str, prompt: str) -> str:
        agent_name = str(agent or "").strip()
        task_prompt = str(prompt or "").strip()
        if not agent_name:
            return "[assign_task] Error: agent is required."
        if not task_prompt:
            return "[assign_task] Error: prompt is required."

        with self._lock:
            subagent = self._created.get(agent_name)
            if subagent is None:
                available = ", ".join(sorted(self._created)) or "(none)"
                return (
                    f"[assign_task] Error: unknown subagent '{agent_name}'. "
                    f"Available subagents: {available}."
                )
            assignment_id = self._assignment_counter
            self._assignment_counter += 1

        result = self._run_created_subagent(
            subagent=subagent,
            prompt=task_prompt,
            assignment_id=assignment_id,
        )
        with self._lock:
            self.assignment_results.append(result)

        report = result.get("prediction", "") or result.get("error", "") or "No report."
        return (
            f"[assign_task] {subagent.name} completed assignment {assignment_id}.\n\n"
            f"{report}"
        )

    def _run_created_subagent(
        self,
        *,
        subagent: CreatedSubagent,
        prompt: str,
        assignment_id: int,
    ) -> dict:
        started = time.time()
        config = self.config
        sub_spec = _agent_spec_for_index(self.sub_spec, subagent.subagent_id)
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
            self.corpus_searcher,
        )
        benchmark_system_prompt = select_multi_system_prompt(
            role_config,
            sub_spec.family,
            question=self.question,
            item_id=self.item_id,
            language=self.language,
        )
        system_prompt = (
            f"{benchmark_system_prompt}\n\n"
            "# Specialized Subagent Role\n"
            f"{subagent.system_prompt}"
        ).strip()
        tools = _build_subagent_tools(
            config=role_config,
            corpus_searcher=self.corpus_searcher,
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
            label=f"swarm_multi_agent_subagent_{subagent.name}",
        )

        benchmark_prompt = format_initial_user_prompt(role_config, self.question)
        user_prompt = f"""
You are subagent '{subagent.name}' in a swarm_multi_agent run.

Original benchmark prompt:
{benchmark_prompt}

Orchestrator assignment:
{prompt}

Use the benchmark tools available to you. Return one concise message to the
orchestrator with key findings, evidence, useful URLs or calculations, a
candidate answer if justified, and any uncertainty.
""".strip()

        error = ""
        try:
            agent.run(user_prompt)
            prediction, termination = _extract_final_content(agent)
        except Exception as exc:  # pragma: no cover - runtime endpoint failures
            prediction = ""
            termination = f"error: {exc}"
            error = str(exc)

        elapsed = time.time() - started
        trajectory_path = ""
        if self.log_dir:
            safe_name = "".join(
                ch if ch.isalnum() or ch in {"-", "_"} else "_"
                for ch in subagent.name
            )
            trajectory_path = os.path.join(
                self.log_dir,
                f"{self.log_name}_swarm_{assignment_id}_{safe_name}.json",
            )
            try:
                agent.save_trajectory(trajectory_path)
            except Exception:
                trajectory_path = ""

        print(
            f"[swarm_multi_agent] {subagent.name} assignment={assignment_id}: "
            f"rounds={getattr(agent.state, 'step', 0)}, "
            f"tool_rounds={getattr(agent.state, 'tool_rounds', 0)}, "
            f"time={elapsed:.1f}s"
        )

        result = {
            "subagent_id": subagent.subagent_id,
            "assignment_id": assignment_id,
            "name": subagent.name,
            "agent_family": sub_spec.family,
            "reasoning_model": sub_spec.model,
            "reasoning_model_base_url": sub_spec.base_url,
            "system_prompt": subagent.system_prompt,
            "assigned_task": {
                "agent": subagent.name,
                "prompt": prompt,
            },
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
        if error:
            result["error"] = error
        return result

    def created_subagents_payload(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "subagent_id": subagent.subagent_id,
                    "name": subagent.name,
                    "system_prompt": subagent.system_prompt,
                }
                for subagent in sorted(
                    self._created.values(),
                    key=lambda item: item.subagent_id,
                )
            ]


class CreateSubagentTool(BaseTool):
    def __init__(self, runtime: SwarmRuntime) -> None:
        super().__init__(
            name="create_subagent",
            description="Create a custom subagent with specific system prompt and name for reuse.",
            parameters=CREATE_SUBAGENT_PARAMETERS,
        )
        self._runtime = runtime

    def execute(self, name: str, system_prompt: str) -> str:
        return self._runtime.create_subagent(
            name=name,
            system_prompt=system_prompt,
        )


class AssignTaskTool(BaseTool):
    def __init__(self, runtime: SwarmRuntime) -> None:
        super().__init__(
            name="assign_task",
            description=(
                "Launch a new agent.\nUsage notes:\n"
                "1. You can launch multiple agents concurrently whenever possible, "
                "to maximize performance;\n"
                "2. When the agent is done, it will return a single message back to you."
            ),
            parameters=ASSIGN_TASK_PARAMETERS,
        )
        self._runtime = runtime

    def execute(self, agent: str, prompt: str) -> str:
        return self._runtime.assign_task(agent=agent, prompt=prompt)


def _install_parallel_assign_task_executor(agent, *, max_workers: int) -> None:
    original_execute_tool = agent._execute_tool

    def execute_one(tool_call: dict) -> tuple[dict, str, dict, str]:
        tool_name = tool_call["function"]["name"]
        tool_args = tool_call["function"].get("arguments", {})
        if not isinstance(tool_args, dict):
            tool_args = {}
        tool_result = original_execute_tool(tool_name, tool_args)
        return tool_call, tool_name, tool_args, tool_result

    def execute_parsed_tool_calls(self, step, tool_calls: list[dict]) -> None:
        assign_calls = [
            tc
            for tc in tool_calls
            if tc.get("function", {}).get("name") == "assign_task"
        ]
        if len(assign_calls) <= 1 or len(assign_calls) != len(tool_calls):
            return self.__class__._execute_parsed_tool_calls(self, step, tool_calls)

        results_by_index: dict[int, tuple[dict, str, dict, str]] = {}
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(assign_calls)))) as executor:
            future_to_index = {
                executor.submit(execute_one, tc): idx
                for idx, tc in enumerate(tool_calls)
            }
            for future in concurrent.futures.as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    results_by_index[idx] = future.result()
                except Exception as exc:
                    tc = tool_calls[idx]
                    tool_name = tc.get("function", {}).get("name", "")
                    tool_args = tc.get("function", {}).get("arguments", {})
                    if not isinstance(tool_args, dict):
                        tool_args = {}
                    results_by_index[idx] = (
                        tc,
                        tool_name,
                        tool_args,
                        f"Error while executing tool '{tool_name}': {exc}",
                    )

        for idx in range(len(tool_calls)):
            tc, tool_name, tool_args, tool_result = results_by_index[idx]
            step.tool_calls.append(
                ToolCallRecord(name=tool_name, args=tool_args, result=tool_result)
            )
            self._fire("after_tool", self.state, tool_name, tool_args, tool_result)
            try:
                messages = self._build_tool_result_messages(
                    tool_name,
                    tool_result,
                    tool_call_id=tc.get("id"),
                )
            except TypeError:
                messages = self._build_tool_result_messages(tool_name, tool_result)
            for message in messages:
                self.messages.append(message)

        self.state.tool_rounds += 1

    agent._execute_parsed_tool_calls = MethodType(execute_parsed_tool_calls, agent)


def _build_meta_system_prompt(config: Configuration, *, question: str, language: Optional[str]) -> str:
    benchmark_prompt = format_initial_user_prompt(config, question)
    language_hint = f"\nLanguage: {language}" if language else ""
    max_subagents = _configured_max_subagents(config)
    return f"""
You are the orchestrator for swarm_multi_agent. You may create and schedule up to {max_subagents} reusable specialized subagents.

You have two orchestration tools:
- create_subagent(name, system_prompt): create a custom subagent with a unique reusable name.
- assign_task(agent, prompt): dispatch work to a created subagent. You may call assign_task multiple times in the same round; independent assignments will run concurrently.

Policy:
- Create no more than {max_subagents} subagents.
- Give each subagent a focused role and clear boundaries.
- Parallelize independent assignments whenever useful.
- After subagent reports return, synthesize the final benchmark answer yourself.
- Follow the benchmark's requested final-answer format exactly.

Benchmark: {config.eval_task}{language_hint}
Original benchmark prompt:
{benchmark_prompt}
""".strip()


def _build_meta_initial_prompt(config: Configuration, question: str) -> str:
    benchmark_prompt = format_initial_user_prompt(config, question)
    max_subagents = _configured_max_subagents(config)
    return f"""
Solve the benchmark question using the swarm_multi_agent setting.

First create up to {max_subagents} useful subagents with create_subagent.
Then use assign_task to dispatch independent investigations. Launch multiple assignments concurrently whenever possible.
Finally, integrate all returned reports into the final benchmark answer.

Original benchmark prompt:
{benchmark_prompt}
""".strip()


def run_swarm_multi_agent(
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
        raise ValueError("swarm_multi_agent requires a benchmark search tool.")

    num_subagents = int(getattr(config, "num_subagents", 3) or 3)
    if num_subagents < 1 or num_subagents > MAX_SWARM_SUBAGENTS:
        raise ValueError(f"num_subagents must be between 1 and {MAX_SWARM_SUBAGENTS}.")

    meta_spec = _resolve_role_spec(config, "meta")
    sub_spec = _resolve_role_spec(config, "sub")
    started = time.time()
    runtime = SwarmRuntime(
        config=config,
        sub_spec=sub_spec,
        corpus_searcher=corpus_searcher,
        question=question,
        answer=answer,
        item_id=item_id,
        language=language,
        log_dir=log_dir,
        log_name=log_name,
        max_subagents=num_subagents,
    )

    meta_output_max_tokens = (
        config.meta_reasoning_output_max_tokens
        if config.meta_reasoning_output_max_tokens is not None
        else config.reasoning_output_max_tokens
    )
    meta_context_window_tokens = (
        config.meta_context_window_tokens
        if int(config.meta_context_window_tokens or 0) > 0
        else config.context_window_tokens
    )
    meta_config = _clone_config_for_role(
        config,
        meta_spec,
        output_max_tokens=meta_output_max_tokens,
        max_llm_calls=config.meta_max_llm_call_per_run,
        context_window_tokens=meta_context_window_tokens,
    )

    meta_tools = _build_subagent_tools(
        config=meta_config,
        corpus_searcher=corpus_searcher,
        spec=meta_spec,
    )
    if not any(getattr(tool, "name", "") == "code_interpreter" for tool in meta_tools):
        from gizmo_runtime.tools.python_tool import PythonTool

        meta_tools.append(PythonTool())
    meta_tools.extend([CreateSubagentTool(runtime), AssignTaskTool(runtime)])

    agent = _new_agent(
        spec=meta_spec,
        system_prompt=_build_meta_system_prompt(
            meta_config,
            question=question,
            language=language,
        ),
        tools=meta_tools,
        max_steps=meta_config.max_llm_call_per_run,
        max_time_seconds=float(getattr(config, "max_time_seconds", 0) or 0) or None,
        llm_config=_build_llm_config(
            meta_config,
            output_max_tokens=meta_output_max_tokens,
        ),
    )
    _install_parallel_assign_task_executor(
        agent,
        max_workers=max(1, min(int(config.subagent_workers or num_subagents), num_subagents)),
    )
    enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
    install_hard_context_window_guard(
        agent,
        context_window_tokens=meta_context_window_tokens,
        encoder=enc,
        include_native_fields=True,
        label="swarm_multi_agent_meta",
    )

    prompt = _build_meta_initial_prompt(meta_config, question)
    agent.run(prompt)

    prediction, termination = _extract_final_content(agent)
    if not prediction or prediction == "No answer found.":
        reports = "\n\n".join(
            result.get("prediction", "") or result.get("error", "")
            for result in runtime.assignment_results
        )
        prediction = reports or "No answer found."
        termination = "no final meta answer; returned subagent reports"

    total_process_time = time.time() - started
    subagent_results = sorted(
        runtime.assignment_results,
        key=lambda item: int(item.get("assignment_id", 0)),
    )
    total_rounds = int(getattr(agent.state, "step", 0)) + sum(
        int(result.get("rounds", 0)) for result in subagent_results
    )
    tool_call_rounds = int(getattr(agent.state, "tool_rounds", 0)) + sum(
        int(result.get("tool_call_rounds", 0)) for result in subagent_results
    )

    meta_trajectory_path = ""
    combined_log_path = ""
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        meta_trajectory_path = os.path.join(log_dir, f"{log_name}_swarm_meta.json")
        agent.save_trajectory(meta_trajectory_path)
        combined_log_path = os.path.join(log_dir, f"{log_name}_swarm_multi_agent.json")
        _save_json(
            combined_log_path,
            {
                "question": question,
                "answer": answer,
                "item_id": item_id,
                "language": language,
                "meta_spec": asdict(meta_spec),
                "sub_spec": asdict(sub_spec),
                "created_subagents": runtime.created_subagents_payload(),
                "subagent_results": subagent_results,
                "meta": {
                    "messages": _messages_for_agent(agent),
                    "trajectory": _serialize_trajectory(agent),
                    "prediction": prediction,
                    "termination": termination,
                    "rounds": getattr(agent.state, "step", 0),
                    "tool_call_rounds": getattr(agent.state, "tool_rounds", 0),
                    "trajectory_path": meta_trajectory_path,
                },
                "prediction": prediction,
                "termination": termination,
                "total_rounds": total_rounds,
                "tool_call_rounds": tool_call_rounds,
                "total_process_time": total_process_time,
            },
        )

    print(
        f"[swarm_multi_agent] item={item_id or '<no-id>'} "
        f"total_rounds={total_rounds}, tool_rounds={tool_call_rounds}, "
        f"time={total_process_time:.1f}s"
    )

    return {
        "question": question,
        "answer": answer,
        "messages": _messages_for_agent(agent),
        "prediction": prediction,
        "termination": termination,
        "token_count": 0,
        "total_process_time": total_process_time,
        "total_rounds": total_rounds,
        "tool_call_rounds": tool_call_rounds,
        "created_subagents": runtime.created_subagents_payload(),
        "subagent_results": subagent_results,
        "meta_synthesis": {
            "messages": _messages_for_agent(agent),
            "trajectory": _serialize_trajectory(agent),
            "prediction": prediction,
            "termination": termination,
            "rounds": getattr(agent.state, "step", 0),
            "tool_call_rounds": getattr(agent.state, "tool_rounds", 0),
            "trajectory_path": meta_trajectory_path,
        },
        "swarm_multi_agent_trajectory_path": combined_log_path,
        "aggagent_trajectory_path": combined_log_path,
    }
