from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from gizmo import __version__, list_run_modes
from gizmo.eval import score
from gizmo.runner import run_benchmark


ROOT = Path(__file__).resolve().parents[1]
AGENT_FAMILIES = ["deepseek", "glm", "gpt", "gpt_oss", "kimi", "qwen"]


def _clean_remainder(args: list[str]) -> list[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


def cmd_list(_args: argparse.Namespace) -> int:
    payload = {
        "families": AGENT_FAMILIES,
        "run_modes": list_run_modes(),
        "datasets": ["bcp", "bc", "bc_zh", "ws", "hle"],
        "toolsets": ["none", "web", "python", "web-python"],
        "context": ["none", "summary"],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    checks = {
        "SERPER_API_KEY": bool(os.environ.get("SERPER_API_KEY") or os.environ.get("SEARCH_API_KEY")),
        "JINA_API_KEY": bool(os.environ.get("JINA_API_KEY")),
        "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
        "REASONING_MODEL": bool(os.environ.get("REASONING_MODEL")),
        "REASONING_MODEL_BASE_URL": bool(os.environ.get("REASONING_MODEL_BASE_URL")),
        "PYTHONPATH": str(ROOT) in os.environ.get("PYTHONPATH", ""),
    }
    print(f"Gizmo root: {ROOT}")
    print(f"Gizmo version: {__version__}")
    for name, ok in checks.items():
        print(f"{name}: {'configured' if ok else 'not set'}")
    print("Python:", sys.executable)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from gizmo import Agent

    agent = Agent(
        family=args.family,
        model=args.model or os.environ.get("REASONING_MODEL", ""),
        api_key=args.api_key or os.environ.get("REASONING_MODEL_API_KEY", "EMPTY"),
        base_url=args.base_url or os.environ.get("REASONING_MODEL_BASE_URL", ""),
        tools=args.tools,
        context=args.context,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
    )
    result = agent.run(args.prompt)
    print(result)
    if args.trajectory:
        agent.save_trajectory(args.trajectory)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    return run_benchmark(
        args.dataset,
        family=args.family,
        mode=args.mode,
        extra_args=_clean_remainder(getattr(args, "forward_args", [])),
    )


def cmd_eval(args: argparse.Namespace) -> int:
    forwarded = _clean_remainder(getattr(args, "forward_args", []))
    if any(item in {"-h", "--help"} for item in forwarded):
        from subprocess import call

        return call([sys.executable, str(ROOT / "SAM/eval/eval.py"), "--help"], cwd=str(ROOT))
    return score(args.benchmark, args.input_file, extra_args=forwarded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gizmo", description="Gizmo agent harness.")
    parser.add_argument("--version", action="version", version=f"gizmo {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List supported families, modes, datasets, and tools.")
    list_parser.set_defaults(func=cmd_list)

    doctor_parser = subparsers.add_parser("doctor", help="Print basic environment checks.")
    doctor_parser.set_defaults(func=cmd_doctor)

    chat_parser = subparsers.add_parser("chat", help="Run one prompt through the public Agent API.")
    chat_parser.add_argument("prompt")
    chat_parser.add_argument("--family", default="qwen", choices=AGENT_FAMILIES)
    chat_parser.add_argument("--model", default="")
    chat_parser.add_argument("--api-key", default="")
    chat_parser.add_argument("--base-url", default="")
    chat_parser.add_argument("--tools", default="web", choices=["none", "web", "python", "web-python"])
    chat_parser.add_argument("--context", default="none", choices=["none", "summary"])
    chat_parser.add_argument("--max-steps", type=int, default=150)
    chat_parser.add_argument("--max-tokens", type=int, default=None)
    chat_parser.add_argument("--temperature", type=float, default=None)
    chat_parser.add_argument("--reasoning-effort", default=None)
    chat_parser.add_argument("--enable-thinking", action="store_true")
    chat_parser.add_argument("--trajectory", default="")
    chat_parser.set_defaults(func=cmd_chat)

    run_parser = subparsers.add_parser("run", help="Run a benchmark through compatibility runners.")
    run_parser.add_argument("dataset", nargs="?", default="bc", help="Dataset: bcp, bc, bc_zh, ws, or hle.")
    run_parser.add_argument("--family", default="qwen", help="Agent family.")
    run_parser.add_argument("--mode", default="single", choices=list_run_modes(), help="Runner mode.")
    run_parser.set_defaults(func=cmd_run)

    eval_parser = subparsers.add_parser("score", aliases=["eval"], help="Score benchmark result JSONL.")
    eval_parser.add_argument("benchmark", help="Benchmark: bc, bcp, bc_zh, ws, or hle.")
    eval_parser.add_argument("input_file", help="Result JSONL file to score.")
    eval_parser.set_defaults(func=cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, forward_args = parser.parse_known_args(argv)
    args.forward_args = forward_args
    return int(args.func(args))
