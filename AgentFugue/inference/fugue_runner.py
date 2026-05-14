"""
fugue_runner.py - Evaluation runner for the fugue_agent page-memory ReAct team.

Supports BrowseCompPlus (BCP, local corpus tools) plus BrowseComp / WideSearch /
HLE (BC / WS / HLE, online search/visit tools). Results are written to a
team-level JSONL plus one JSONL file per agent.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
TOOLKIT_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
GIZMO_ROOT = TOOLKIT_ROOT

for path in (CURRENT_DIR, TOOLKIT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from agent_tool_utils import CorpusSearcher
from multi_agent_config import Configuration
from dataset_runtime import (
    build_corpus_searcher,
    get_dataset_spec,
    is_online_dataset,
    normalize_dataset,
    resolve_dataset_paths,
    uses_hle_extended_tools,
)
from eval_resume_utils import load_jsonl, prepare_resume, resolve_log_dir

if TYPE_CHECKING:
    from fugue_agent import AgentSpec


def _load_fugue_impl():
    from fugue_agent import parse_agent_specs, run_multi_agent

    return parse_agent_specs, run_multi_agent


def process_item(
    item: dict,
    config: Configuration,
    corpus_searcher: CorpusSearcher,
    log_dir: Optional[str] = None,
) -> dict:
    question = item["question"]
    answer = item.get("golden_answers", "")
    item_id = item.get("id", "")
    language = item.get("language")
    try:
        _, run_multi_agent = _load_fugue_impl()
        result = run_multi_agent(
            question=question,
            answer=answer,
            config=config,
            corpus_searcher=corpus_searcher,
            item_id=item_id,
            language=language,
            log_dir=log_dir,
            log_name=item_id or "trajectory",
        )
        return {"id": item_id, **result}
    except Exception as exc:
        print(f"Error processing item {item_id}: {exc}")
        import traceback

        traceback.print_exc()
        return {
            "id": item_id,
            "question": question,
            "answer": answer,
            "error": str(exc),
            "agent_results": [],
        }


def require_memory_config(config: Configuration) -> None:
    if not config.memory_model or not config.memory_model_base_url:
        raise ValueError(
            "fugue_agent requires explicit --memory_model and "
            "--memory_model_base_url."
        )


def _safe_model_tag(model: str, fallback: str) -> str:
    return (model or fallback).split("/")[-1].replace(" ", "_")


def _team_model_tag(agent_specs: list[AgentSpec]) -> str:
    family_counts: dict[str, int] = {}
    ordered_parts: list[str] = []
    for spec in agent_specs:
        family_counts[spec.family] = family_counts.get(spec.family, 0) + 1
        ordered_parts.append(f"{spec.family}-{_safe_model_tag(spec.model, spec.agent_name)}")

    if len(ordered_parts) <= 3:
        return "_".join(ordered_parts)

    summary = "_".join(f"{family}{count}" for family, count in sorted(family_counts.items()))
    return f"mixed_{len(agent_specs)}agents_{summary}"


def _team_result_path(
    results_dir: str,
    version: str,
    agent_specs: list[AgentSpec],
) -> str:
    return os.path.join(
        results_dir,
        f"eval_results_{_team_model_tag(agent_specs)}_{version}_team.jsonl",
    )


def _result_paths_for_agents(
    results_dir: str,
    version: str,
    agent_specs: list[AgentSpec],
) -> list[str]:
    return [
        os.path.join(
            results_dir,
            (
                f"eval_results_{spec.family}_{_safe_model_tag(spec.model, spec.agent_name)}_"
                f"{version}_agent{spec.agent_id}.jsonl"
            ),
        )
        for spec in agent_specs
    ]


def resolve_fugue_dataset_paths(config: Configuration, dataset: str) -> dict[str, str]:
    """Resolve benchmark paths under the unified SAM data tree."""
    return resolve_dataset_paths(config, dataset)


def _agent_error_record(
    result: dict,
    agent_spec: AgentSpec,
) -> dict:
    error = result.get("error", "")
    return {
        "id": result.get("id", ""),
        "question": result.get("question", ""),
        "answer": result.get("answer", ""),
        "messages": [],
        "trajectory": {},
        "prediction": "",
        "termination": f"error: {error}" if error else "error",
        "token_count": 0,
        "rounds": 0,
        "tool_call_rounds": 0,
        "agent_id": agent_spec.agent_id,
        "agent_name": agent_spec.agent_name,
        "agent_family": agent_spec.family,
        "reasoning_model": agent_spec.model,
        "reasoning_model_base_url": agent_spec.base_url,
        "total_process_time": result.get("total_process_time", 0.0),
        "shared_memory": result.get("shared_memory", ""),
        "memory_page_count": len(result.get("memory_pages", [])),
        "memory_trace_path": "",
        "trajectory_path": "",
        "aggagent_trajectory_path": "",
        "error": error,
    }


def _record_for_agent_result(
    result: dict,
    agent_result: dict,
    fallback_agent_spec: AgentSpec,
) -> dict:
    aid = int(agent_result.get("agent_id", fallback_agent_spec.agent_id))
    return {
        "id": result.get("id", ""),
        "question": result.get("question", ""),
        "answer": result.get("answer", ""),
        "messages": agent_result.get("messages", []),
        "trajectory": agent_result.get("trajectory", {}),
        "prediction": agent_result.get("prediction", ""),
        "termination": agent_result.get("termination", ""),
        "token_count": agent_result.get("token_count", 0),
        "rounds": agent_result.get("rounds", 0),
        "tool_call_rounds": agent_result.get("tool_call_rounds", 0),
        "agent_id": aid,
        "agent_name": agent_result.get("name", fallback_agent_spec.agent_name),
        "agent_family": agent_result.get("agent_family", fallback_agent_spec.family),
        "reasoning_model": agent_result.get("reasoning_model", fallback_agent_spec.model),
        "reasoning_model_base_url": agent_result.get(
            "reasoning_model_base_url",
            fallback_agent_spec.base_url,
        ),
        "total_process_time": result.get("total_process_time", 0.0),
        "shared_memory": agent_result.get(
            "shared_memory",
            result.get("shared_memory", ""),
        ),
        "memory_page_count": len(result.get("memory_pages", [])),
        "memory_trace_path": agent_result.get("memory_trace_path", ""),
        "trajectory_path": agent_result.get("trajectory_path", ""),
        "aggagent_trajectory_path": agent_result.get("aggagent_trajectory_path", ""),
    }


def _write_per_agent_records(
    result: dict,
    agent_specs: list[AgentSpec],
    files,
) -> None:
    agent_results = result.get("agent_results", [])
    if agent_results:
        for fallback_aid, agent_result in enumerate(agent_results):
            aid = int(agent_result.get("agent_id", fallback_aid))
            if aid < 0 or aid >= len(files):
                continue
            record = _record_for_agent_result(
                result,
                agent_result,
                fallback_agent_spec=agent_specs[aid],
            )
            files[aid].write(json.dumps(record, ensure_ascii=False) + "\n")
            files[aid].flush()
        return

    for aid, agent_spec in enumerate(agent_specs):
        record = _agent_error_record(result=result, agent_spec=agent_spec)
        files[aid].write(json.dumps(record, ensure_ascii=False) + "\n")
        files[aid].flush()


def _load_team_records_best_effort(path: str) -> tuple[list[dict], int]:
    records: list[dict] = []
    malformed_lines = 0
    if not os.path.exists(path):
        return records, malformed_lines

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue
            if isinstance(payload, dict):
                records.append(payload)

    return records, malformed_lines


def _sync_agent_result_files_from_team_result(
    team_result_path: str,
    agent_result_paths: list[str],
    agent_specs: list[AgentSpec],
) -> tuple[int, int]:
    team_records, malformed_lines = _load_team_records_best_effort(team_result_path)
    if not team_records and malformed_lines == 0:
        return 0, 0

    files = [open(path, "w", encoding="utf-8") for path in agent_result_paths]
    try:
        for result in team_records:
            _write_per_agent_records(result, agent_specs, files)
    finally:
        for fp in files:
            fp.close()

    return len(team_records), malformed_lines


def run_evaluation(config: Configuration) -> None:
    require_memory_config(config)
    parse_agent_specs, _ = _load_fugue_impl()

    dataset = normalize_dataset(config.eval_task)
    spec = get_dataset_spec(dataset)
    paths = resolve_fugue_dataset_paths(config, dataset)
    agent_specs = parse_agent_specs(config)

    corpus_searcher = build_corpus_searcher(config, dataset)

    os.makedirs(paths["results_dir"], exist_ok=True)
    eval_data = load_jsonl(paths["eval_data_path"])
    team_result_path = _team_result_path(paths["results_dir"], config.version, agent_specs)
    agent_result_paths = _result_paths_for_agents(
        paths["results_dir"],
        config.version,
        agent_specs,
    )

    run_prefix = f"{_team_model_tag(agent_specs)}_multi_{config.version}"
    log_state = resolve_log_dir(
        paths["logs_base_dir"],
        team_result_path,
        run_prefix=run_prefix,
        resume=bool(getattr(config, "resume", True)),
    )
    log_dir = log_state["log_dir"]
    resume_state = prepare_resume(
        eval_data,
        team_result_path,
        resume=bool(getattr(config, "resume", True)),
    )
    pending_items = resume_state["pending_items"]
    skipped_count = int(resume_state["skipped_count"])
    existing_records = int(resume_state["existing_records"])
    malformed_lines = int(resume_state["malformed_lines"])
    rebuilt_records = 0
    rebuilt_malformed_lines = 0
    if bool(getattr(config, "resume", True)) and os.path.exists(team_result_path):
        rebuilt_records, rebuilt_malformed_lines = _sync_agent_result_files_from_team_result(
            team_result_path,
            agent_result_paths,
            agent_specs,
        )

    print(
        f"Running {spec['display_name']} evaluation "
        "(Gizmo / Multi-Agent / Page Memory)"
    )
    print(f"Eval Data -> {paths['eval_data_path']}")
    print(f"Logs     -> {log_dir}/")
    if log_state["reused_existing"]:
        print(
            f"[Resume] Reusing existing log directory ({log_state['source']}) -> "
            f"{log_dir}/"
        )
    if malformed_lines > 0:
        print(
            f"[Resume] Ignoring {malformed_lines} malformed or partial lines from "
            "the existing team result file."
        )
    if rebuilt_records > 0:
        print(
            f"[Resume] Rebuilt {len(agent_result_paths)} per-agent result files from "
            f"{rebuilt_records} existing team records."
        )
    if rebuilt_malformed_lines > 0:
        print(
            f"[Resume] Per-agent rebuild skipped {rebuilt_malformed_lines} malformed "
            "or partial team-result lines."
        )
    if skipped_count > 0:
        print(
            f"[Resume] Found {existing_records} existing team records; skipping "
            f"{skipped_count}/{len(eval_data)} completed items."
        )
    elif bool(getattr(config, "resume", True)) and os.path.exists(team_result_path):
        print(
            f"[Resume] Existing team result file found but no completed items were matched; "
            f"processing all {len(eval_data)} items."
        )
    print(
        f"Processing {len(pending_items)} pending items with "
        f"{config.question_workers} question workers x {len(agent_specs)} agents "
        f"= up to {config.question_workers * len(agent_specs)} agent threads"
    )
    if config.question_workers * len(agent_specs) > 20:
        print(
            "[Concurrency] Warning: high effective concurrency may overload model/tool endpoints."
        )
    print(f"Team Result -> {team_result_path}")
    print("Agent Results ->")
    for path in agent_result_paths:
        print(f"  - {path}")

    if not pending_items:
        print(
            f"Evaluation already complete. {skipped_count}/{len(eval_data)} items "
            f"are already present in {team_result_path}"
        )
        return

    process_func = partial(
        process_item,
        config=config,
        corpus_searcher=corpus_searcher,
        log_dir=log_dir,
    )

    completed_count = 0
    file_mode = resume_state["file_mode"]
    agent_file_mode = "a" if file_mode == "a" else "w"
    with open(team_result_path, file_mode, encoding="utf-8") as team_file:
        agent_files = [
            open(path, agent_file_mode, encoding="utf-8")
            for path in agent_result_paths
        ]
        try:
            with ThreadPoolExecutor(max_workers=config.question_workers) as executor:
                futures = [executor.submit(process_func, item) for item in pending_items]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        result = future.result()
                        team_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                        team_file.flush()
                        _write_per_agent_records(result, agent_specs, agent_files)
                        completed_count += 1
                        print(
                            f"Completed {skipped_count + completed_count}/{len(eval_data)} items"
                        )
                    except Exception as exc:
                        print(f"Error retrieving future result: {exc}")
        finally:
            for fp in agent_files:
                fp.close()

    print(
        f"Evaluation complete. {skipped_count + completed_count}/{len(eval_data)} "
        f"items are now present in {team_result_path}"
    )


def print_configuration(config: Configuration) -> None:
    require_memory_config(config)
    parse_agent_specs, _ = _load_fugue_impl()

    dataset = normalize_dataset(config.eval_task)
    spec = get_dataset_spec(dataset)
    paths = resolve_fugue_dataset_paths(config, dataset)
    agent_specs = parse_agent_specs(config)
    reasoning_output_max_tokens = getattr(config, "reasoning_output_max_tokens", None)

    print("=" * 60)
    print("ReAct Agent Evaluation Configuration (Gizmo / Multi / Page Memory)")
    print("=" * 60)
    print(f"  Task:             {dataset}")
    print(f"  Dataset:          {spec['full_name']}")
    print(f"  Version:          {config.version}")
    print(f"  Num Agents:       {len(agent_specs)}")
    print(f"  Auxiliary Model:  {config.auxiliary_model or '(same as reasoning)'}")
    print(
        f"    URL:            "
        f"{config.auxiliary_model_base_url or '(same as reasoning)'}"
    )
    print(f"  Memory Model:     {config.memory_model}")
    print(f"    URL:            {config.memory_model_base_url}")

    if is_online_dataset(dataset):
        print(
            "  Search API Key:   "
            f"{'configured' if config.search_api_key else '(not set)'}"
        )
        if uses_hle_extended_tools(dataset):
            print(
                "  Scholar API Key:  "
                f"{'configured' if config.scholar_api_key else '(not set)'}"
            )
        print(
            "  Jina API Key:     "
            f"{'configured' if config.jina_api_key else '(not set)'}"
        )
        print(f"  Visit Max Tok:    {config.visit_max_content_tokens}")
    else:
        print(f"  Embed Model:      {config.embed_model}")
        print(f"    URL:            {config.embed_api_url}")
        print(f"  Corpus Index:     {config.corpus_index_path}")
        print(f"  Corpus Data:      {config.corpus_data_path}")
        print(f"  Top-K:            {config.corpus_search_top_k}")
        print(f"  Snippet Tokens:   {config.snippet_max_tokens}")

    print(f"  Eval Data:        {paths['eval_data_path']}")
    print(f"  Results Dir:      {paths['results_dir']}")
    print(f"  Logs Base Dir:    {paths['logs_base_dir']}")
    print(
        "  Reasoning Out:    "
        f"{reasoning_output_max_tokens if reasoning_output_max_tokens is not None else '(backend auto)'}"
    )
    print(f"  Reasoning Effort: {config.reasoning_effort or '(provider default)'}")
    print(f"  Resume:           {config.resume}")
    print(f"  Context Window:   {config.context_window_tokens}")
    print(f"  Context Mgmt Tok: {config.context_management_tokens}")
    print(f"  Page Max Tokens:  {config.page_max_tokens}")
    print(f"  Memory Tool Pages:{config.memory_tool_max_pages}")
    print(
        "  Memory Store/Ag:  "
        f"{config.shared_memory_max_pages_per_agent if config.shared_memory_max_pages_per_agent is not None else '(unlimited)'}"
    )
    print(f"  Max LLM Calls:    {config.max_llm_call_per_run}")
    print(f"  Question Workers: {config.question_workers}")
    print(f"  Enable Thinking:  {config.enable_thinking}")
    print(
        "  LLM Stream:       "
        f"{config.llm_stream if config.llm_stream is not None else '(agent default)'}"
    )
    print("  Agent Specs:")
    for spec in agent_specs:
        print(
            f"    {spec.agent_name}: family={spec.family} model={spec.model} "
            f"url={spec.base_url}"
        )
    print("=" * 60)
    print()


def main(default_eval_task: Optional[str] = None) -> None:
    config = Configuration.from_args()
    if default_eval_task:
        config.eval_task = default_eval_task

    print_configuration(config)
    run_evaluation(config)


if __name__ == "__main__":
    main()
