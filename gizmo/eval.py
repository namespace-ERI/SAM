from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def score(
    benchmark: str,
    input_file: str,
    *,
    judge_model: str = "",
    judge_base_url: str = "",
    judge_api_key: str = "",
    extra_args: list[str] | None = None,
) -> int:
    command = [
        sys.executable,
        str(ROOT / "SAM" / "eval" / "eval.py"),
        "--benchmark",
        benchmark,
        "--input_file",
        input_file,
    ]
    if judge_model:
        command += ["--judge_model", judge_model]
    if judge_base_url:
        command += ["--judge_base_url", judge_base_url]
    if judge_api_key:
        command += ["--judge_api_key", judge_api_key]
    command += list(extra_args or [])
    return subprocess.call(command, cwd=str(ROOT))
