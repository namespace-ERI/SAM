from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


_MODE_TO_COMMAND = {
    "single": lambda dataset, family: ["bash", str(ROOT / "SAM/scripts/run_task.sh"), family, dataset],
    "memory": lambda dataset, family: ["bash", str(ROOT / "SAM/scripts/run_task_with_memory.sh"), family, dataset],
    "multi-memory": lambda dataset, family: ["bash", str(ROOT / "SAM/scripts/run_task_multi_with_memory.sh"), dataset],
    "agentfugue-naive": lambda dataset, family: [
        "bash",
        str(ROOT / "AgentFugue/scripts/run_task.sh"),
        family,
        dataset,
        "--multi_agent_setting",
        "naive_multi_agent",
    ],
    "agentfugue-swarm": lambda dataset, family: [
        "bash",
        str(ROOT / "AgentFugue/scripts/run_task.sh"),
        family,
        dataset,
        "--multi_agent_setting",
        "swarm_multi_agent",
    ],
    "agentfugue-fugue": lambda dataset, family: [
        "bash",
        str(ROOT / "AgentFugue/scripts/run_fugue_agent.sh"),
        family,
        dataset,
    ],
}


def run_benchmark(
    dataset: str = "bc",
    *,
    family: str = "qwen",
    mode: str = "single",
    extra_args: list[str] | None = None,
) -> int:
    if mode not in _MODE_TO_COMMAND:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_MODE_TO_COMMAND)}.")
    command = _MODE_TO_COMMAND[mode](dataset, family) + list(extra_args or [])
    return subprocess.call(command, cwd=str(ROOT))


def list_run_modes() -> list[str]:
    return sorted(_MODE_TO_COMMAND)
