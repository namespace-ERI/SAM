from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


TOOLKIT_ROOT = Path(__file__).resolve().parents[1]


def _pythonpath(*extra: Path) -> str:
    paths = [str(TOOLKIT_ROOT), *(str(path) for path in extra)]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    return os.pathsep.join(paths)


def _run(command: list[str], *, cwd: Path, extra_pythonpath: tuple[Path, ...] = ()) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = _pythonpath(*extra_pythonpath)
    return subprocess.call(command, cwd=str(cwd), env=env)


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("dataset", nargs="?", default="bc", help="Dataset: bcp, bc, bc_zh, ws, or hle.")
    parser.add_argument("--agent-family", default="qwen", help="Agent family: qwen, glm, kimi, or deepseek.")
    parser.add_argument(
        "--mode",
        default="single",
        choices=[
            "single",
            "single-memory",
            "multi-memory",
            "agentfugue-naive",
            "agentfugue-swarm",
            "agentfugue-fugue",
        ],
        help="Runner mode.",
    )


def _clean_remainder(args: list[str]) -> list[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


def cmd_run(args: argparse.Namespace) -> int:
    runner_args = _clean_remainder(getattr(args, "forward_args", []))
    sam_scripts = TOOLKIT_ROOT / "SAM" / "scripts"
    agentfugue_scripts = TOOLKIT_ROOT / "AgentFugue" / "scripts"

    if args.mode == "single":
        command = ["bash", str(sam_scripts / "run_task.sh"), args.agent_family, args.dataset, *runner_args]
        return _run(command, cwd=TOOLKIT_ROOT)
    if args.mode == "single-memory":
        command = [
            "bash",
            str(sam_scripts / "run_task_with_memory.sh"),
            args.agent_family,
            args.dataset,
            *runner_args,
        ]
        return _run(command, cwd=TOOLKIT_ROOT)
    if args.mode == "multi-memory":
        command = ["bash", str(sam_scripts / "run_task_multi_with_memory.sh"), args.dataset, *runner_args]
        return _run(command, cwd=TOOLKIT_ROOT)
    if args.mode == "agentfugue-fugue":
        command = [
            "bash",
            str(agentfugue_scripts / "run_fugue_agent.sh"),
            args.agent_family,
            args.dataset,
            *runner_args,
        ]
        return _run(command, cwd=TOOLKIT_ROOT)

    setting = "swarm_multi_agent" if args.mode == "agentfugue-swarm" else "naive_multi_agent"
    command = [
        "bash",
        str(agentfugue_scripts / "run_task.sh"),
        args.agent_family,
        args.dataset,
        "--multi_agent_setting",
        setting,
        *runner_args,
    ]
    return _run(command, cwd=TOOLKIT_ROOT)


def cmd_eval(args: argparse.Namespace) -> int:
    forwarded = _clean_remainder(getattr(args, "forward_args", []))
    if any(item in {"-h", "--help"} for item in forwarded):
        command = [
            sys.executable,
            str(TOOLKIT_ROOT / "SAM" / "eval" / "eval.py"),
            "--help",
        ]
        return _run(command, cwd=TOOLKIT_ROOT)

    command = [
        sys.executable,
        str(TOOLKIT_ROOT / "SAM" / "eval" / "eval.py"),
        "--benchmark",
        args.benchmark,
        "--input_file",
        args.input_file,
        *forwarded,
    ]
    return _run(command, cwd=TOOLKIT_ROOT)


def cmd_doctor(_args: argparse.Namespace) -> int:
    checks = {
        "SERPER_API_KEY": bool(os.environ.get("SERPER_API_KEY") or os.environ.get("SEARCH_API_KEY")),
        "JINA_API_KEY": bool(os.environ.get("JINA_API_KEY")),
        "PYTHONPATH": str(TOOLKIT_ROOT) in os.environ.get("PYTHONPATH", ""),
    }
    print(f"SAM Toolkit root: {TOOLKIT_ROOT}")
    for name, ok in checks.items():
        print(f"{name}: {'configured' if ok else 'not set'}")
    print("Python:", sys.executable)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sam-toolkit", description="SAM Toolkit command line interface.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a SAM or AgentFugue benchmark runner.")
    _add_common_run_args(run_parser)
    run_parser.set_defaults(func=cmd_run)

    eval_parser = subparsers.add_parser("eval", help="Run the unified evaluator.")
    eval_parser.add_argument("benchmark", help="Benchmark: bc, bcp, bc_zh, ws, or hle.")
    eval_parser.add_argument("input_file", help="Result JSONL file to score.")
    eval_parser.set_defaults(func=cmd_eval)

    doctor_parser = subparsers.add_parser("doctor", help="Print basic environment checks.")
    doctor_parser.set_defaults(func=cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, forward_args = parser.parse_known_args(argv)
    args.forward_args = forward_args
    return int(args.func(args))
