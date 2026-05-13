#!/usr/bin/env python3
"""Run AggAgent answer aggregation over AgentFugue trajectory logs.

This wrapper is intentionally small around the bundled AggAgent code under
``third_party/AggAgent``. It accepts AgentFugue's saved trajectories directly,
including either:

1. flat directories with ``*.json`` trajectory files, or
2. multi-agent directories such as ``aggagent/agent1/*.json`` and
   ``aggagent/agent2/*.json``.

The output directory receives the upstream AggAgent logs plus a compact
``aggregated_answers_k{K}.jsonl`` file that is easier to consume downstream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


AGENTFUGUE_ROOT = Path(__file__).resolve().parents[1]
TOOLKIT_ROOT = AGENTFUGUE_ROOT.parent
SAM_ROOT = TOOLKIT_ROOT / "SAM"

DEFAULT_AGGAGENT_ROOT = TOOLKIT_ROOT / "third_party" / "AggAgent"
DEFAULT_INPUT_DIR = SAM_ROOT / "data" / "BrowseComp" / "logs"
DEFAULT_OUTPUT_DIR = AGENTFUGUE_ROOT / "aggregate" / "output"


TASK_CHOICES = (
    "browsecomp",
    "browsecomp-plus",
    "deepsearchqa",
    "hle",
    "researchrubrics",
    "healthbench",
)
STRATEGY_CHOICES = (
    "aggagent",
    "solagg",
    "summagg",
    "pass",
    "mv",
    "wmv",
    "bon",
    "fewtool",
    "heuristic",
    "all",
)
LLM_STRATEGIES = ("solagg", "summagg", "aggagent")
HEURISTIC_STRATEGIES = ("pass", "mv", "wmv", "bon", "fewtool")
LOG_PREFIX_BY_STRATEGY = {
    "aggagent": "aggagent",
    "solagg": "solagg",
    "summagg": "summagg",
}
INPUT_JUDGE_STRATEGIES = set(HEURISTIC_STRATEGIES) | {"heuristic", "all"}


def natural_key(value: str | Path) -> list[Any]:
    """Sort paths with embedded numbers in human order."""
    text = str(value)
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def has_json_files(path: Path) -> bool:
    return path.is_dir() and any(child.is_file() and child.suffix == ".json" for child in path.iterdir())


def find_json_leaf_dirs(path: Path) -> list[Path]:
    """Find leaf-like directories that contain JSON files."""
    if not path.is_dir():
        return []

    leaves: list[Path] = []
    stack = [path]
    while stack:
        current = stack.pop()
        subdirs = [child for child in current.iterdir() if child.is_dir()]
        if has_json_files(current):
            leaves.append(current)
            continue
        stack.extend(subdirs)
    return sorted(leaves, key=natural_key)


def resolve_run_dirs(input_paths: list[Path]) -> list[Path]:
    """Resolve user inputs to one directory per trajectory set / agent."""
    run_dirs: list[Path] = []
    for raw_path in input_paths:
        path = raw_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")

        # If the user passes the parent run directory, prefer its aggagent logs.
        aggagent_child = path / "aggagent"
        if aggagent_child.is_dir():
            path = aggagent_child

        direct_json_subdirs = sorted(
            [child for child in path.iterdir() if child.is_dir() and has_json_files(child)],
            key=natural_key,
        )
        if direct_json_subdirs:
            run_dirs.extend(direct_json_subdirs)
        elif has_json_files(path):
            run_dirs.append(path)
        else:
            run_dirs.extend(find_json_leaf_dirs(path))

    deduped: list[Path] = []
    seen: set[Path] = set()
    for run_dir in run_dirs:
        resolved = run_dir.resolve()
        if resolved not in seen:
            deduped.append(resolved)
            seen.add(resolved)

    if not deduped:
        raise ValueError(
            "No trajectory JSON directories found. Expected either a flat "
            "directory of *.json files or subdirectories such as agent1/agent2."
        )
    return deduped


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def first_user_message(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if content is not None:
                return str(content)
    return ""


def final_assistant_message(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        if content is not None:
            return str(content)
    return ""


def normalize_record(data: Any, path: Path, run_dir: Path, run_index: int) -> dict[str, Any]:
    """Normalize AgentFugue/AggAgent trajectory JSON into AggAgent result dicts."""
    if isinstance(data, list):
        messages = data
        record: dict[str, Any] = {
            "id": path.stem,
            "question": first_user_message(messages),
            "answer": "",
            "prediction": final_assistant_message(messages),
            "messages": messages,
            "trajectory": messages,
            "metadata": {"format": "bare_openai_messages"},
        }
    elif isinstance(data, dict):
        record = dict(data)
        messages = record.get("messages")
        if not isinstance(messages, list):
            trajectory = record.get("trajectory")
            messages = trajectory if isinstance(trajectory, list) else []
            record["messages"] = messages
        if not isinstance(record.get("trajectory"), list):
            record["trajectory"] = messages
        if not record.get("question"):
            record["question"] = first_user_message(messages)
        if not record.get("prediction"):
            record["prediction"] = final_assistant_message(messages)
        if not record.get("id"):
            record["id"] = path.stem
        if "answer" not in record:
            record["answer"] = ""
    else:
        raise TypeError(f"Unsupported JSON top-level type in {path}: {type(data).__name__}")

    metadata = dict(record.get("metadata") or {})
    metadata.update(
        {
            "source_path": str(path),
            "source_dir": str(run_dir),
            "run_index": run_index,
        }
    )
    record["metadata"] = metadata
    record["_problem_id"] = path.stem
    record["_source_file"] = str(path)
    record["_source_dir"] = str(run_dir)
    record["_run_index"] = run_index
    return record


def load_results(
    run_dirs: list[Path],
    *,
    strict: bool = False,
    max_items: int = 0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load and group trajectory records by filename stem."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_dir_counts: dict[str, int] = {}
    warnings: list[str] = []

    for run_index, run_dir in enumerate(run_dirs):
        json_files = sorted(run_dir.glob("*.json"), key=natural_key)
        per_dir_counts[str(run_dir)] = len(json_files)
        seen_in_dir: set[str] = set()
        for path in json_files:
            problem_id = path.stem
            if problem_id in seen_in_dir:
                warnings.append(f"Duplicate problem id {problem_id!r} in {run_dir}")
                continue
            seen_in_dir.add(problem_id)
            record = normalize_record(load_json(path), path, run_dir, run_index)
            grouped[problem_id].append(record)

    n = len(run_dirs)
    complete_ids = [pid for pid, records in grouped.items() if len(records) == n]
    incomplete = {pid: len(records) for pid, records in grouped.items() if len(records) != n}
    if incomplete:
        sample = dict(list(sorted(incomplete.items(), key=lambda item: natural_key(item[0])))[:20])
        message = (
            f"{len(incomplete)} problems do not have trajectories from all {n} run dirs. "
            f"Sample counts: {sample}"
        )
        if strict:
            raise ValueError(message)
        warnings.append(message)

    complete_ids = sorted(complete_ids, key=natural_key)
    if max_items and max_items > 0:
        complete_ids = complete_ids[:max_items]

    filtered = {pid: grouped[pid] for pid in complete_ids}
    manifest = {
        "run_dirs": [str(path) for path in run_dirs],
        "num_run_dirs": n,
        "per_dir_counts": per_dir_counts,
        "num_grouped_problems": len(grouped),
        "num_complete_problems": len(complete_ids),
        "num_incomplete_problems": len(incomplete),
        "warnings": warnings,
    }
    return filtered, manifest


def setup_aggagent_imports(aggagent_root: Path) -> None:
    root = aggagent_root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"AggAgent root does not exist: {root}")
    for path in (root, root / "aggregation"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def cache_key_for_record(record: dict[str, Any]) -> str:
    payload = {
        "id": record.get("id") or record.get("_problem_id"),
        "question": record.get("question", ""),
        "answer": record.get("answer", ""),
        "prediction": record.get("prediction", ""),
        "source_file": record.get("_source_file", ""),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_auto_judge_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {}
    cache: dict[str, Any] = {}
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = entry.get("cache_key")
            if key:
                cache[key] = entry
    return cache


def write_auto_judge_cache_entry(cache_path: Path, entry: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def needs_auto_judge(record: dict[str, Any]) -> bool:
    auto_judge = record.get("auto_judge")
    if isinstance(auto_judge, dict) and auto_judge:
        return False
    return bool(record.get("prediction")) and bool(record.get("answer"))


def build_judge_litellm_kwargs(
    *,
    judge_model: str,
    judge_api_base: str,
    judge_api_key: str,
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    model_lower = judge_model.lower()
    kwargs: dict[str, Any] = {
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 0.0,
    }

    if judge_model.startswith(("openai/", "gemini/", "hosted_vllm/")):
        kwargs["model"] = judge_model
        if judge_api_key:
            kwargs["api_key"] = judge_api_key
        if judge_api_base and not judge_model.startswith("gemini/"):
            kwargs["api_base"] = judge_api_base
    elif "gemini" in model_lower:
        kwargs["model"] = "gemini/" + judge_model
        kwargs["api_key"] = judge_api_key or os.getenv("GEMINI_API_KEY")
    elif "gpt" in model_lower and not judge_api_base:
        kwargs["model"] = "openai/" + judge_model
        kwargs["api_key"] = judge_api_key or os.getenv("OPENAI_API_KEY")
    elif judge_api_base:
        kwargs["model"] = "hosted_vllm/" + judge_model
        kwargs["api_base"] = judge_api_base
        kwargs["api_key"] = judge_api_key or "EMPTY"
    else:
        kwargs["model"] = judge_model
        kwargs["api_key"] = judge_api_key or "EMPTY"

    return kwargs


def compute_auto_judge_with_endpoint(
    *,
    prediction: str,
    item: dict[str, Any],
    task: str,
    judge_model: str,
    judge_api_base: str,
    judge_api_key: str,
) -> dict[str, Any]:
    import litellm
    from evaluation import get_evaluator

    evaluator = get_evaluator(task)
    prompt = evaluator.build_prompt(prediction, item)
    kwargs = build_judge_litellm_kwargs(
        judge_model=judge_model,
        judge_api_base=judge_api_base,
        judge_api_key=judge_api_key,
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        response = litellm.completion(**kwargs)
        judge_text = response.choices[0].message.content or ""
        judge_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", judge_text.strip())
        return evaluator.parse_response(judge_text)
    except Exception as exc:
        return evaluator.default_response(err_msg=f"Error: {type(exc).__name__}: {exc}")


def add_auto_judges(
    results: dict[str, list[dict[str, Any]]],
    *,
    output_dir: Path,
    task: str,
    judge_model: str,
    judge_api_base: str,
    judge_api_key: str,
    max_workers: int,
) -> dict[str, Any]:
    """Add cached auto_judge fields for input trajectories before heuristic scoring."""
    cache_path = output_dir / "input_auto_judge_cache.jsonl"
    cache = load_auto_judge_cache(cache_path)
    pending: list[tuple[str, str, dict[str, Any]]] = []
    reused = 0
    skipped = 0

    for problem_id, records in results.items():
        for record in records:
            if not needs_auto_judge(record):
                if isinstance(record.get("auto_judge"), dict) and record.get("auto_judge"):
                    skipped += 1
                continue
            key = cache_key_for_record(record)
            cached = cache.get(key)
            if cached and isinstance(cached.get("auto_judge"), dict):
                record["auto_judge"] = cached["auto_judge"]
                record["_input_auto_judge_cache_key"] = key
                reused += 1
            else:
                pending.append((problem_id, key, record))

    if not pending:
        return {
            "cache_path": str(cache_path),
            "new": 0,
            "reused": reused,
            "skipped": skipped,
            "missing": 0,
        }

    completed = 0
    missing = 0

    def score_one(item: tuple[str, str, dict[str, Any]]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        problem_id, key, record = item
        judge_item = {"question": record.get("question", ""), **record}
        auto_judge = compute_auto_judge_with_endpoint(
            prediction=record.get("prediction", ""),
            item=judge_item,
            task=task,
            judge_model=judge_model,
            judge_api_base=judge_api_base,
            judge_api_key=judge_api_key,
        )
        entry = {
            "cache_key": key,
            "problem_id": problem_id,
            "source_file": record.get("_source_file", ""),
            "judge_model": judge_model,
            "judge_api_base": judge_api_base,
            "auto_judge": auto_judge,
        }
        return problem_id, key, record, entry

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        futures = [executor.submit(score_one, item) for item in pending]
        for future in as_completed(futures):
            try:
                _problem_id, key, record, entry = future.result()
            except Exception as exc:
                missing += 1
                print(f"Warning: failed to compute input auto_judge: {type(exc).__name__}: {exc}")
                continue
            record["auto_judge"] = entry["auto_judge"]
            record["_input_auto_judge_cache_key"] = key
            write_auto_judge_cache_entry(cache_path, entry)
            completed += 1

    return {
        "cache_path": str(cache_path),
        "new": completed,
        "reused": reused,
        "skipped": skipped,
        "missing": missing,
    }


def build_source_predictions(
    results: dict[str, list[dict[str, Any]]],
    problem_id: str,
    combo: list[int],
) -> list[dict[str, Any]]:
    records = results.get(problem_id, [])
    output = []
    for run_index in combo:
        if run_index >= len(records):
            continue
        record = records[run_index]
        output.append(
            {
                "run_index": run_index,
                "source_file": record.get("_source_file", ""),
                "prediction": record.get("prediction", ""),
                "termination": record.get("termination", ""),
                "metadata": record.get("metadata", {}),
            }
        )
    return output


def write_compact_answers(
    *,
    output_dir: Path,
    k_values: list[int],
    results: dict[str, list[dict[str, Any]]],
    strategy_name: str,
) -> list[Path]:
    """Create compact answer JSONL files from upstream AggAgent logs."""
    log_prefix = LOG_PREFIX_BY_STRATEGY.get(strategy_name)
    if not log_prefix:
        return []

    question_to_problem_id = {
        records[0].get("question", ""): problem_id
        for problem_id, records in results.items()
        if records
    }
    written: list[Path] = []

    for k in k_values:
        log_path = output_dir / f"{log_prefix}_logs_k{k}.jsonl"
        if strategy_name == "aggagent":
            compact_path = output_dir / f"aggregated_answers_k{k}.jsonl"
        else:
            compact_path = output_dir / f"aggregated_answers_{log_prefix}_k{k}.jsonl"
        if not log_path.exists():
            continue

        with log_path.open("r", encoding="utf-8") as src, compact_path.open(
            "w", encoding="utf-8"
        ) as dst:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                question = entry.get("question", "")
                problem_id = question_to_problem_id.get(question, "")
                combo = entry.get("combo") or []
                compact = {
                    "id": problem_id,
                    "strategy": strategy_name,
                    "question": question,
                    "answer": (results.get(problem_id) or [{}])[0].get("answer", ""),
                    "prediction": entry.get("prediction"),
                    "auto_judge": entry.get("auto_judge"),
                    "is_correct": entry.get("is_correct"),
                    "combo": combo,
                    "source_predictions": build_source_predictions(results, problem_id, combo),
                    "aggregation_time": entry.get("aggregation_time"),
                    "aggregation_cost": entry.get("aggregation_cost"),
                    "error": entry.get("error"),
                    "metadata": entry.get("metadata", {}),
                }
                dst.write(json.dumps(compact, ensure_ascii=False) + "\n")
        written.append(compact_path)

    return written


def strategy_kwargs(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    return {
        "model": args.model,
        "api_base": args.api_base,
        "api_key": args.api_key or None,
        "task": args.task,
        "max_workers": args.max_workers,
        "output_dir": str(output_dir),
        "resume": not args.no_resume,
        "skip_score": not args.score,
    }


def run_selected_strategies(
    *,
    args: argparse.Namespace,
    results: dict[str, list[dict[str, Any]]],
    n: int,
    k_values: list[int],
    output_dir: Path,
) -> list[str]:
    from aggregation._strategy import get_heuristic_strategies, get_strategy

    kwargs = strategy_kwargs(args, output_dir)
    completed: list[str] = []

    if args.strategy == "heuristic":
        strategies = get_heuristic_strategies(**kwargs)
        for strategy in strategies:
            strategy.run(results, n, k_values=k_values)
            completed.append(strategy.name.lower())
        return completed

    if args.strategy == "all":
        strategies = get_heuristic_strategies(**kwargs)
        for strategy in strategies:
            strategy.run(results, n, k_values=k_values)
            completed.append(strategy.name.lower())
        for name in LLM_STRATEGIES:
            strategy = get_strategy(name, **kwargs)
            strategy.run(results, n, k_values=k_values)
            completed.append(name)
        return completed

    strategy = get_strategy(args.strategy, **kwargs)
    strategy.run(results, n, k_values=k_values)
    return [args.strategy]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate AgentFugue trajectories with upstream AggAgent."
    )
    parser.add_argument(
        "--aggagent_root",
        type=Path,
        default=Path(os.environ.get("AGGAGENT_ROOT", DEFAULT_AGGAGENT_ROOT)),
        help="Path to the upstream AggAgent checkout.",
    )
    parser.add_argument(
        "--input_dir",
        action="append",
        type=Path,
        default=[],
        help=(
            "Trajectory directory. Pass multiple times for separate agent dirs. "
            "If omitted, uses SAM/data/BrowseComp/logs."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR)),
        help="Directory for AggAgent logs and compact answer files.",
    )
    parser.add_argument("--model", default=os.environ.get("MODEL", "Qwen3.5-35B-A3B"))
    parser.add_argument(
        "--api_base",
        default=os.environ.get("API_BASE", "http://localhost:8005/v1"),
    )
    parser.add_argument(
        "--api_key",
        default=os.environ.get("API_KEY", ""),
        help=(
            "API key for the aggregation model endpoint. For local vLLM/OpenAI-compatible "
            "servers that do not require auth, leave unset. You can also set API_KEY."
        ),
    )
    parser.add_argument("--task", default=os.environ.get("TASK", "browsecomp"), choices=TASK_CHOICES)
    parser.add_argument(
        "--strategy",
        default=os.environ.get("STRATEGY", "aggagent"),
        choices=STRATEGY_CHOICES,
        help=(
            "Aggregation strategy. Use aggagent/solagg/summagg to generate "
            "new aggregated answers; heuristic/pass/mv/wmv/bon/fewtool are "
            "upstream evaluation baselines."
        ),
    )
    parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=None,
        help="Aggregation k value(s). Defaults to N, the number of discovered run dirs.",
    )
    parser.add_argument("--max_workers", type=int, default=int(os.environ.get("MAX_WORKERS", "2")))
    parser.add_argument(
        "--judge_model",
        default=os.environ.get("JUDGE_MODEL", os.environ.get("MODEL", "gpt-4.1")),
        help="Judge model used when filling missing input auto_judge fields before heuristic scoring.",
    )
    parser.add_argument(
        "--judge_api_base",
        default=os.environ.get("JUDGE_API_BASE", os.environ.get("API_BASE", "")),
        help="API base for filling missing input auto_judge fields. Defaults to API_BASE.",
    )
    parser.add_argument(
        "--judge_api_key",
        default=os.environ.get("JUDGE_API_KEY", os.environ.get("API_KEY", "")),
        help="API key for filling missing input auto_judge fields. Defaults to API_KEY.",
    )
    parser.add_argument(
        "--no_input_auto_judge",
        action="store_true",
        help="Do not fill missing auto_judge fields on input trajectories before heuristic strategies.",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Run AggAgent's judge after aggregation. Default skips judging and only aggregates answers.",
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Do not resume existing aggagent_logs_k*.jsonl files; truncate and rerun.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any problem is missing from one of the run dirs.",
    )
    parser.add_argument(
        "--max_items",
        type=int,
        default=0,
        help="Debug helper: aggregate only the first N complete problems.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only discover and validate trajectory dirs; do not call the model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dirs = args.input_dir or [DEFAULT_INPUT_DIR]
    run_dirs = resolve_run_dirs(input_dirs)
    results, manifest = load_results(run_dirs, strict=args.strict, max_items=args.max_items)

    n = len(run_dirs)
    if n == 0:
        raise ValueError("No run dirs found")
    if not results:
        raise ValueError("No complete problems found across all run dirs")

    k_values = args.k or [n]
    too_large = [k for k in k_values if k > n]
    if too_large:
        raise ValueError(f"k cannot exceed number of run dirs N={n}; got {too_large}")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.update(
        {
            "input_dirs": [str(path) for path in input_dirs],
            "output_dir": str(output_dir),
            "model": args.model,
            "api_base": args.api_base,
            "api_key_set": bool(args.api_key),
            "task": args.task,
            "strategy": args.strategy,
            "k_values": k_values,
            "max_workers": args.max_workers,
            "judge_model": args.judge_model,
            "judge_api_base": args.judge_api_base,
            "judge_api_key_set": bool(args.judge_api_key),
            "input_auto_judge": bool(args.strategy in INPUT_JUDGE_STRATEGIES and not args.no_input_auto_judge),
            "score": bool(args.score),
            "resume": not args.no_resume,
        }
    )

    print(f"Discovered {n} run dir(s):")
    for idx, run_dir in enumerate(run_dirs):
        print(f"  [{idx}] {run_dir} ({manifest['per_dir_counts'][str(run_dir)]} json files)")
    print(f"Complete problems: {len(results)}")
    if manifest["warnings"]:
        for warning in manifest["warnings"]:
            print(f"Warning: {warning}")
    if n == 1:
        print(
            "Warning: only one trajectory set was discovered. The selected strategy will run at k=1; "
            "for two-agent aggregation, pass a directory with agent1/agent2 subdirs or "
            "pass --input_dir twice."
        )
    print(f"Strategy: {args.strategy}")
    print(f"Output directory: {output_dir}")

    if args.dry_run:
        dump_json(output_dir / "manifest.json", manifest)
        print("Dry run complete; no aggregation model calls were made.")
        return

    setup_aggagent_imports(args.aggagent_root)
    if args.strategy in INPUT_JUDGE_STRATEGIES and not args.no_input_auto_judge:
        print(f"Filling missing input auto_judge with judge model: {args.judge_model}")
        stats = add_auto_judges(
            results,
            output_dir=output_dir,
            task=args.task,
            judge_model=args.judge_model,
            judge_api_base=args.judge_api_base,
            judge_api_key=args.judge_api_key,
            max_workers=args.max_workers,
        )
        manifest["input_auto_judge_stats"] = stats
        print(
            "Input auto_judge: "
            f"new={stats['new']} reused={stats['reused']} "
            f"skipped={stats['skipped']} missing={stats['missing']}"
        )
    dump_json(output_dir / "manifest.json", manifest)

    completed_strategies = run_selected_strategies(
        args=args,
        results=results,
        n=n,
        k_values=k_values,
        output_dir=output_dir,
    )

    compact_paths: list[Path] = []
    for strategy_name in completed_strategies:
        compact_paths.extend(
            write_compact_answers(
                output_dir=output_dir,
                k_values=k_values,
                results=results,
                strategy_name=strategy_name,
            )
        )
    if compact_paths:
        print("Compact answer files:")
        for path in compact_paths:
            print(f"  {path}")
    else:
        print(
            "No compact answer file was written. This is expected for heuristic "
            "strategies, or if no LLM aggregation log was produced."
        )


if __name__ == "__main__":
    main()
