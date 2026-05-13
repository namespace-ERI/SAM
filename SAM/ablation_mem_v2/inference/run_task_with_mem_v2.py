"""
run_task_with_mem_v2.py — Shared evaluation runner for page-based memory-v2
single-agent Gizmo backends.
"""

import concurrent.futures
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Optional

CURRENT_INFERENCE_DIR = Path(__file__).resolve().parent
SAM_INFERENCE_DIR = CURRENT_INFERENCE_DIR.parents[1] / "inference"
sys.path.insert(0, str(CURRENT_INFERENCE_DIR))
if str(SAM_INFERENCE_DIR) not in sys.path:
    sys.path.append(str(SAM_INFERENCE_DIR))

from agent_tool_utils import CorpusSearcher, normalize_agent_family
from config import Configuration
from dataset_runtime import (
    build_corpus_searcher,
    get_dataset_spec,
    is_online_dataset,
    normalize_dataset,
    resolve_dataset_paths,
    uses_hle_extended_tools,
)
from eval_resume_utils import load_jsonl, prepare_resume, resolve_log_dir
from single_agent_react_with_mem_v2 import run_react_agent


def process_item(
    item: dict,
    config: Configuration,
    corpus_searcher: CorpusSearcher,
    agent_family: str,
    log_dir: Optional[str] = None,
) -> dict:
    question = item["question"]
    answer = item.get("golden_answers", "")
    item_id = item.get("id", "")
    language = item.get("language")
    try:
        result = run_react_agent(
            question,
            answer,
            config,
            corpus_searcher=corpus_searcher,
            item_id=item_id,
            language=language,
            log_dir=log_dir,
            log_name=item_id,
            agent_family=agent_family,
        )
        return {"id": item_id, **result}
    except Exception as exc:
        print(f"Error processing item {item_id}: {exc}")
        return {
            "id": item_id,
            "question": question,
            "answer": answer,
            "error": str(exc),
        }


def require_memory_config(config: Configuration) -> None:
    if not config.memory_model or not config.memory_model_base_url:
        raise ValueError(
            "run_task_with_mem_v2.py requires explicit --memory_model and "
            "--memory_model_base_url."
        )


def run_evaluation(config: Configuration, *, agent_family: Optional[str] = None) -> None:
    require_memory_config(config)

    resolved_family = normalize_agent_family(
        agent_family or getattr(config, "agent_family", "qwen")
    )
    dataset = normalize_dataset(config.eval_task)
    spec = get_dataset_spec(dataset)
    paths = resolve_dataset_paths(config, dataset)
    model_tag = config.reasoning_model.split("/")[-1]

    corpus_searcher = build_corpus_searcher(config, dataset)

    os.makedirs(paths["results_dir"], exist_ok=True)
    eval_data = load_jsonl(paths["eval_data_path"])
    result_path = os.path.join(
        paths["results_dir"], f"eval_results_{model_tag}_{config.version}.jsonl"
    )
    log_state = resolve_log_dir(
        paths["logs_base_dir"],
        result_path,
        run_prefix=f"{model_tag}_{config.version}",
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
        f"(Gizmo / {resolved_family.upper()} / Memory / V2)"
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
    print(
        f"Processing {len(pending_items)} pending items with {config.question_workers} workers"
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
        agent_family=resolved_family,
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


def print_configuration(
    config: Configuration,
    *,
    agent_family: Optional[str] = None,
) -> None:
    require_memory_config(config)

    resolved_family = normalize_agent_family(
        agent_family or getattr(config, "agent_family", "qwen")
    )
    dataset = normalize_dataset(config.eval_task)
    spec = get_dataset_spec(dataset)
    paths = resolve_dataset_paths(config, dataset)
    reasoning_output_max_tokens = getattr(config, "reasoning_output_max_tokens", None)

    print("=" * 60)
    print(
        f"ReAct Agent Evaluation Configuration "
        f"(Gizmo / {resolved_family.upper()} / With Memory V2)"
    )
    print("=" * 60)
    print(f"  Agent Family:     {resolved_family}")
    print(f"  Task:             {dataset}")
    print(f"  Dataset:          {spec['full_name']}")
    print(f"  Version:          {config.version}")
    print(f"  Reasoning Model:  {config.reasoning_model}")
    print(f"    URL:            {config.reasoning_model_base_url}")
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
    print(
        "  Memory Prompt Pg: "
        f"{config.memory_prompt_max_pages if config.memory_prompt_max_pages is not None else '(all)'}"
    )
    print(f"  Memory Ablation:  {getattr(config, 'memory_ablation_mode', 'none')}")
    print(
        "  Memory Tool Pg:   "
        f"{getattr(config, 'memory_tool_max_pages', 5)}"
    )
    print(f"  Max LLM Calls:    {config.max_llm_call_per_run}")
    print(f"  Question Workers: {config.question_workers}")
    print(f"  Enable Thinking:  {config.enable_thinking}")
    print(f"  LLM Stream:       {config.llm_stream if config.llm_stream is not None else '(agent default)'}")
    print("=" * 60)
    print()


def main(
    default_eval_task: Optional[str] = None,
    *,
    default_agent_family: Optional[str] = None,
) -> None:
    config = Configuration.from_runnable_config()
    if default_eval_task:
        config.eval_task = default_eval_task
    if default_agent_family:
        config.agent_family = default_agent_family

    print_configuration(config, agent_family=config.agent_family)
    run_evaluation(config, agent_family=config.agent_family)


if __name__ == "__main__":
    main()
