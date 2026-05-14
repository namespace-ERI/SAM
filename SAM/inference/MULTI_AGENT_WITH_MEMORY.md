# Multi-Agent Page Memory

This note describes the SAM page-memory multi-agent runner. It is kept as
implementation documentation for people who need to inspect the runner internals;
normal users should start from the root README.

## Concept

The runner launches several ReAct agents for the same benchmark item. Each agent
keeps its own live conversation, but all agents share a thread-safe page-memory
store. When a live context grows beyond the configured soft budget, older turns
are flushed into summarized memory pages. Later prompts include compact page
summaries, and agents can call the `memory` tool to retrieve detailed content
from their own pages or teammate pages.

## Main Files

- `multi_agent_react_with_memory.py`: shared page-memory execution logic.
- `run_task_multi_with_memory.py`: benchmark runner and result writer.
- `SAM/scripts/run_task_multi_with_memory.sh`: shell wrapper with dataset and
  model-family defaults.
- `AgentFugue/inference/fugue_agent.py`: AgentFugue version of the same shared
  page-memory team pattern.

Legacy page-memory filenames are compatibility wrappers only.

## Common Commands

```bash
bash SAM/scripts/run_task_multi_with_memory.sh hle
```

Direct Python usage:

```bash
PYTHONPATH=/path/to/SAM-Toolkit \
python3 SAM/inference/run_task_multi_with_memory.py \
  --dataset hle \
  --num_agents 3 \
  --agent_families qwen,qwen,qwen \
  --agent_models Qwen3.5-35B-A3B,Qwen3.5-35B-A3B,Qwen3.5-35B-A3B \
  --agent_urls http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8001/v1 \
  --agent_api_keys EMPTY,EMPTY,EMPTY \
  --memory_model Qwen3.5-9B \
  --memory_model_base_url http://localhost:8003/v1 \
  --search_api_key "$SERPER_API_KEY" \
  --jina_api_key "$JINA_API_KEY"
```

## Key Parameters

- `--context_window_tokens`: hard model context budget.
- `--context_management_tokens`: soft budget that triggers page-memory flushing.
- `--page_max_tokens`: maximum raw-token budget stored in each page.
- `--memory_prompt_max_pages`: latest pages shown in the first prompt.
- `--memory_tool_max_pages`: maximum pages a `memory` call can retrieve.
- `--shared_memory_max_teammate_pages`: teammate page summaries shown to each
  agent.

## Flow

```text
run_task_multi_with_memory.sh
  -> run_task_multi_with_memory.py
    -> parse AgentSpec entries
    -> run_multi_agent(...)
      -> shared page store
      -> per-agent ReAct loop
      -> SharedMemoryTurnManager
      -> memory/search/visit tools
      -> team synthesis and result JSONL
```
