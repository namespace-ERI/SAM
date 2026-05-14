"""
run_task.py - Gizmo multi-agent baseline runner.

Supported settings:
  - naive_multi_agent: fixed meta decomposition, up to 3 parallel search agents,
    then meta synthesis.
  - swarm_multi_agent: meta orchestrator with create_subagent and assign_task
    tools, up to 3 dynamically created subagents, and parallel assignment.
  - fugue_agent: page-memory multi-agent team with shared page memory.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Optional


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
TOOLKIT_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
GIZMO_ROOT = TOOLKIT_ROOT

for path in (CURRENT_DIR, TOOLKIT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from agent_tool_utils import CorpusSearcher, normalize_agent_family
from dataset_runtime import (
    build_corpus_searcher,
    get_dataset_spec,
    is_online_dataset,
    normalize_dataset,
    resolve_dataset_paths,
    uses_hle_extended_tools,
)
from eval_resume_utils import load_jsonl, prepare_resume, resolve_log_dir
from multi_agent_config import Configuration


def resolve_multi_agent_dataset_paths(config: Configuration, dataset: str) -> dict[str, str]:
    """Resolve benchmark paths under the unified SAM data tree."""
    return resolve_dataset_paths(config, dataset)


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
        setting = str(config.multi_agent_setting or "naive_multi_agent").strip()
        if setting == "naive_multi_agent":
            from naive_multi_agent import run_naive_multi_agent as run_multi_agent
        elif setting == "swarm_multi_agent":
            from swarm_multi_agent import run_swarm_multi_agent as run_multi_agent
        elif setting == "fugue_agent":
            from fugue_agent import run_multi_agent
        else:
            raise ValueError(f"Unsupported multi_agent_setting: {setting}")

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
            "prediction": "",
            "termination": f"error: {exc}",
            "subagent_results": [],
        }


def _safe_model_tag(model: str, fallback: str) -> str:
    tag = (model or fallback).split("/")[-1]
    return tag.replace(" ", "_")


def _role_model_tag(config: Configuration) -> str:
    meta_model = config.meta_reasoning_model or config.reasoning_model
    sub_model = config.sub_reasoning_model or config.reasoning_model
    meta_tag = _safe_model_tag(meta_model, "meta")
    sub_tag = _safe_model_tag(sub_model, "sub")
    if meta_tag == sub_tag:
        return meta_tag
    return f"meta-{meta_tag}_sub-{sub_tag}"


def run_evaluation(config: Configuration) -> None:
    setting = str(config.multi_agent_setting or "naive_multi_agent").strip()
    if setting == "fugue_agent":
        from fugue_runner import run_evaluation as run_fugue_evaluation

        run_fugue_evaluation(config)
        return

    dataset = normalize_dataset(config.eval_task)
    spec = get_dataset_spec(dataset)
    paths = resolve_multi_agent_dataset_paths(config, dataset)
    model_tag = _role_model_tag(config)

    corpus_searcher = build_corpus_searcher(config, dataset)

    os.makedirs(paths["results_dir"], exist_ok=True)
    eval_data = load_jsonl(paths["eval_data_path"])
    result_path = os.path.join(
        paths["results_dir"],
        f"eval_results_{model_tag}_{config.version}.jsonl",
    )
    run_prefix = f"{model_tag}_{setting}_{config.version}"
    log_state = resolve_log_dir(
        paths["logs_base_dir"],
        result_path,
        run_prefix=run_prefix,
        resume=bool(getattr(config, "resume", True)),
    )
    log_dir = log_state["log_dir"]
    resume_state = prepare_resume(
        eval_data,
        result_path,
        resume=bool(getattr(config, "resume", True)),
    )
    pending_items = resume_state["pending_items"]
    skipped_count = int(resume_state["skipped_count"])
    existing_records = int(resume_state["existing_records"])
    malformed_lines = int(resume_state["malformed_lines"])

    print(
        f"Running {spec['display_name']} evaluation "
        f"({setting} / Gizmo / {config.num_subagents} subagents max)"
    )
    print(f"Eval Data -> {paths['eval_data_path']}")
    print(f"Results  -> {result_path}")
    print(f"Logs     -> {log_dir}/")
    if log_state["reused_existing"]:
        print(
            f"[Resume] Reusing existing log directory ({log_state['source']}) -> "
            f"{log_dir}/"
        )
    if malformed_lines > 0:
        print(
            f"[Resume] Ignoring {malformed_lines} malformed or partial lines from "
            "the existing result file."
        )
    if skipped_count > 0:
        print(
            f"[Resume] Found {existing_records} existing records; skipping "
            f"{skipped_count}/{len(eval_data)} completed items."
        )
    elif bool(getattr(config, "resume", True)) and os.path.exists(result_path):
        print(
            f"[Resume] Existing result file found but no completed items were matched; "
            f"processing all {len(eval_data)} items."
        )

    effective_agent_threads = int(config.question_workers) * int(config.num_subagents)
    print(
        f"Processing {len(pending_items)} pending items with "
        f"{config.question_workers} question workers x {config.num_subagents} subagents "
        f"= up to {effective_agent_threads} subagent threads"
    )
    if effective_agent_threads > 20:
        print(
            "[Concurrency] Warning: high effective concurrency may overload model/tool endpoints."
        )

    if not pending_items:
        print(
            f"Evaluation already complete. {skipped_count}/{len(eval_data)} items "
            f"are already present in {result_path}"
        )
        return

    process_func = partial(
        process_item,
        config=config,
        corpus_searcher=corpus_searcher,
        log_dir=log_dir,
    )

    completed_count = 0
    with open(result_path, resume_state["file_mode"], encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=config.question_workers) as executor:
            futures = [executor.submit(process_func, item) for item in pending_items]
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
                    completed_count += 1
                    print(
                        f"Completed {skipped_count + completed_count}/{len(eval_data)} items"
                    )
                except Exception as exc:
                    print(f"Error retrieving future result: {exc}")

    print(
        f"Evaluation complete. {skipped_count + completed_count}/{len(eval_data)} "
        f"items are now present in {result_path}"
    )


def print_configuration(config: Configuration) -> None:
    setting = str(config.multi_agent_setting or "naive_multi_agent").strip()
    if setting == "fugue_agent":
        from fugue_runner import print_configuration as print_fugue_configuration

        print_fugue_configuration(config)
        return

    dataset = normalize_dataset(config.eval_task)
    spec = get_dataset_spec(dataset)
    paths = resolve_multi_agent_dataset_paths(config, dataset)
    meta_family = normalize_agent_family(config.meta_agent_family or config.agent_family)
    sub_family = normalize_agent_family(config.sub_agent_family or config.agent_family)
    meta_model = config.meta_reasoning_model or config.reasoning_model
    sub_model = config.sub_reasoning_model or config.reasoning_model
    meta_url = config.meta_reasoning_model_base_url or config.reasoning_model_base_url
    sub_url = config.sub_reasoning_model_base_url or config.reasoning_model_base_url
    meta_window = config.meta_context_window_tokens or config.context_window_tokens
    sub_window = config.sub_context_window_tokens or config.context_window_tokens
    sub_rounds = config.sub_max_llm_call_per_run or config.max_llm_call_per_run

    print("=" * 72)
    print("Multi-Agent Evaluation Configuration (Gizmo Tools)")
    print("=" * 72)
    print(f"  Setting:          {setting}")
    print(f"  Task:             {dataset}")
    print(f"  Dataset:          {spec['full_name']}")
    print(f"  Version:          {config.version}")
    print(f"  Num Subagents:    {config.num_subagents}")
    print(f"  Meta Agent:       family={meta_family} model={meta_model}")
    print(f"    URL:            {meta_url}")
    print(f"    Max Rounds:     {config.meta_max_llm_call_per_run}")
    print(f"    Window Tokens:  {meta_window}")
    print(f"  Subagents:        family={sub_family} model={sub_model}")
    print(f"    URL:            {sub_url}")
    print(f"    Max Rounds:     {sub_rounds}")
    print(f"    Window Tokens:  {sub_window}")
    print(f"    Report Tokens:  {config.subagent_report_max_tokens}")
    print(f"  Auxiliary Model:  {config.auxiliary_model or '(same as reasoning)'}")
    print(
        f"    URL:            "
        f"{config.auxiliary_model_base_url or '(same as reasoning)'}"
    )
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
    print(f"  Resume:           {config.resume}")
    print(f"  Question Workers: {config.question_workers}")
    print(f"  Subagent Workers: {config.subagent_workers}")
    print(f"  Reasoning Effort: {config.reasoning_effort or '(provider default)'}")
    print(f"  Enable Thinking:  {config.enable_thinking}")
    print(
        "  LLM Stream:       "
        f"{config.llm_stream if config.llm_stream is not None else '(agent default)'}"
    )
    print("=" * 72)
    print()


def main(default_eval_task: Optional[str] = None) -> None:
    config = Configuration.from_args()
    if default_eval_task:
        config.eval_task = default_eval_task

    print_configuration(config)
    run_evaluation(config)


if __name__ == "__main__":
    main()
