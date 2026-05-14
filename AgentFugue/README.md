# Multi-Agent Baselines

This directory contains three Gizmo-based multi-agent baseline settings:

- `naive_multi_agent`: a meta-agent decomposes each question into up to three fixed subagent tasks, runs the subagents in parallel, then synthesizes the final benchmark answer.
- `swarm_multi_agent`: a meta-agent has `create_subagent` and `assign_task` orchestration tools, can dynamically create up to three reusable subagents, and can schedule independent subagent assignments in parallel.
- `fugue_agent`: the SAM `run_task_multi_with_memory.py` setting moved into AgentFugue, with multiple parallel ReAct agents sharing overflow-triggered page memory.

All settings reuse the SAM dataset paths, result JSONL shape, resume logic, and benchmark tool stacks.

Run the default naive setting:

```bash
bash AgentFugue/scripts/run_task.sh glm bc
```

Run the swarm setting:

```bash
MULTI_AGENT_SETTING=swarm_multi_agent \
bash AgentFugue/scripts/run_task.sh glm bc
```

Run the fugue setting:

```bash
bash AgentFugue/scripts/run_fugue_agent.sh glm bc
```

For `fugue_agent`, the wrapper accepts the same dataset choices and model-family defaults as `run_task.sh`, plus the SAM page-memory knobs such as `NUM_AGENTS`, `AGENT_FAMILIES`, `AGENT_MODELS`, `AGENT_URLS`, `AGENT_API_KEYS`, `MEMORY_MODEL`, `MEMORY_MODEL_BASE_URL`, `CONTEXT_MANAGEMENT_TOKENS`, and `PAGE_MAX_TOKENS`.

Online datasets use `SERPER_API_KEY` for search/scholar calls and `JINA_API_KEY`
for page reads. The legacy rag proxy is not used.
