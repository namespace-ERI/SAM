#!/usr/bin/env python3
"""Unified evaluator entry point for SAM.

This is the only public evaluator CLI under `SAM/eval`.

Dispatch:
- `bc` / `bc_zh` / `bcp` / `hle` -> `qa_core`
- `ws` / `widesearch` / `wide_search` -> `widesearch_core`
"""

from __future__ import annotations

import sys
from typing import Sequence

WS_BENCHMARKS = {"ws", "widesearch", "wide_search"}
QA_BENCHMARKS = {
    "bc",
    "bc_zh",
    "bc-zh",
    "browsecomp",
    "browsecomp_en",
    "browsecomp_en_full",
    "browsecomp_zh",
    "browsecomp-zh",
    "browsecompzh",
    "bcp",
    "browsecompplus",
    "browsecomp_plus",
    "hle",
}
ALL_BENCHMARKS = sorted(WS_BENCHMARKS | QA_BENCHMARKS)


def extract_benchmark(argv: Sequence[str]) -> str | None:
    for idx, arg in enumerate(argv):
        if arg == "--benchmark" and idx + 1 < len(argv):
            return argv[idx + 1].strip().lower()
        if arg.startswith("--benchmark="):
            return arg.split("=", 1)[1].strip().lower()
    return None


def strip_benchmark_arg(argv: Sequence[str]) -> list[str]:
    stripped: list[str] = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "--benchmark":
            skip_next = True
            continue
        if arg.startswith("--benchmark="):
            continue
        stripped.append(arg)
    return stripped


def print_help() -> None:
    print(
        "Usage:\n"
        "  python eval/eval.py --benchmark {bc,bc_zh,bcp,hle,ws} [benchmark-specific args...]\n\n"
        "Examples:\n"
        "  python eval/eval.py --benchmark hle --input_file /path/to/run.jsonl "
        "--judge_model Qwen3-32B --judge_base_url http://localhost:8004/v1 --judge_api_key EMPTY\n"
        "  python eval/eval.py --benchmark ws --input_file /path/to/run.jsonl "
        "--judge_model Qwen3-32B --judge_base_url http://localhost:8004/v1 --judge_api_key EMPTY\n\n"
        "Notes:\n"
        "  - QA benchmarks (`bc`, `bc_zh`, `bcp`, `hle`) are handled by `qa_core`.\n"
        "  - WideSearch (`ws`) is handled by `widesearch_core`.\n"
        "  - Multiple `--input_file` are supported. QA computes pass@k; WideSearch computes best-of-k summary.\n"
    )


def run_module(main_fn, argv: Sequence[str]) -> None:
    original_argv = sys.argv[:]
    try:
        sys.argv = [original_argv[0], *argv]
        main_fn()
    finally:
        sys.argv = original_argv


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv or argv[0] in {"-h", "--help"}:
        print_help()
        return

    benchmark = extract_benchmark(argv)
    if benchmark is None:
        raise SystemExit(
            "Missing --benchmark. Valid values: " + ", ".join(ALL_BENCHMARKS)
        )

    if benchmark in WS_BENCHMARKS:
        import widesearch_core

        run_module(widesearch_core.main, strip_benchmark_arg(argv))
        return

    if benchmark in QA_BENCHMARKS:
        import qa_core

        run_module(qa_core.main, argv)
        return

    raise SystemExit(
        f"Unsupported --benchmark={benchmark}. Valid values: " + ", ".join(ALL_BENCHMARKS)
    )


if __name__ == "__main__":
    main()
