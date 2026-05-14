# Gizmo

Gizmo is a Python-first agent harness for long-horizon search, web reading,
context management, page memory, multi-agent benchmark runners, and evaluation.
The public surface is the `gizmo` package. The lower-level model and tool
adapters live under `gizmo_runtime` and are treated as implementation pieces.

## Quick Start

Install in editable mode:

```bash
python3 -m pip install -e .
```

Run one prompt from Python:

```python
from gizmo import Agent

agent = Agent(
    family="deepseek",
    model="deepseek-v4-flash",
    base_url="https://aigc.x-see.cn/v1",
    api_key="...",
    tools="web",
)

answer = agent.run("What is the latest public information about example.com?")
print(answer)
```

Use environment variables instead:

```bash
export REASONING_MODEL=deepseek-v4-flash
export REASONING_MODEL_BASE_URL=https://aigc.x-see.cn/v1
export REASONING_MODEL_API_KEY=...
export SERPER_API_KEY=...
export JINA_API_KEY=...
```

```python
from gizmo import Agent

agent = Agent.from_env(family="deepseek", tools="web")
print(agent.run("Find the answer and cite useful evidence."))
```

## CLI

```bash
gizmo doctor
gizmo list

gizmo chat "Search the web for the answer." \
  --family deepseek \
  --model deepseek-v4-flash \
  --base-url "$REASONING_MODEL_BASE_URL" \
  --api-key "$REASONING_MODEL_API_KEY" \
  --tools web
```

Benchmark compatibility runners are still available behind the public CLI:

```bash
gizmo run bc --family deepseek --mode single -- \
  --reasoning_model deepseek-v4-flash \
  --reasoning_model_base_url "$REASONING_MODEL_BASE_URL" \
  --reasoning_model_api_key "$REASONING_MODEL_API_KEY" \
  --question_workers 1

gizmo run bc --family deepseek --mode memory -- \
  --memory_model deepseek-v4-flash \
  --memory_model_base_url "$REASONING_MODEL_BASE_URL" \
  --memory_model_api_key "$REASONING_MODEL_API_KEY"

gizmo run hle --mode multi-memory -- \
  --num_agents 2 \
  --agent_families deepseek,deepseek \
  --agent_models deepseek-v4-flash,deepseek-v4-flash \
  --agent_urls "$REASONING_MODEL_BASE_URL,$REASONING_MODEL_BASE_URL" \
  --agent_api_keys "$REASONING_MODEL_API_KEY,$REASONING_MODEL_API_KEY"
```

Score a result file:

```bash
gizmo score bc SAM/data/BrowseComp/results/eval_results.jsonl -- \
  --judge_model deepseek-v4-flash \
  --judge_base_url "$REASONING_MODEL_BASE_URL" \
  --judge_api_key "$REASONING_MODEL_API_KEY"
```

Arguments after `--` are forwarded to the legacy benchmark runner or evaluator.

## Public API

Primary imports:

```python
from gizmo import (
    Agent,
    AgentConfig,
    ContextConfig,
    ModelConfig,
    RunConfig,
    TeamConfig,
    ToolConfig,
    list_agent_families,
    list_run_modes,
    run_benchmark,
    score,
)
```

Supported model families:

- `qwen`
- `glm`
- `kimi`
- `deepseek`
- `gpt`
- `gpt_oss`

Toolsets:

- `none`
- `web`: Serper search plus Jina Reader visit
- `python`: local persistent Python tool
- `web-python`: web tools plus Python

Context strategies:

- `none`
- `summary`: rolling summary context manager

Example with dataclass configuration:

```python
from gizmo import Agent, AgentConfig, ContextConfig, ModelConfig, ToolConfig

agent = Agent(
    config=AgentConfig(
        model=ModelConfig(
            family="deepseek",
            model="deepseek-v4-flash",
            base_url="https://aigc.x-see.cn/v1",
            api_key="...",
            max_tokens=8192,
        ),
        tools=ToolConfig(toolset="web"),
        context=ContextConfig(strategy="summary", max_input_tokens=64000),
        max_steps=100,
    )
)
```

## Online Tools

Gizmo uses official Serper and Jina Reader APIs for online runs:

```bash
export SERPER_API_KEY="..."
export JINA_API_KEY="..."
export SCHOLAR_API_KEY="$SERPER_API_KEY"
```

The implementation details are isolated in `gizmo_runtime`:

- `gizmo_runtime.tools.SearchTool`: `https://google.serper.dev/search`
- `gizmo_runtime.tools.GoogleScholarTool`: `https://google.serper.dev/scholar`
- `gizmo_runtime.tools.VisitTool`: `https://r.jina.ai/<target-url>`

The old rag proxy path is not used.

## Repository Layout

```text
Gizmo/
  gizmo/                # public Python API and CLI
  gizmo_runtime/        # internal model, tool, prompt, and context adapters
  SAM/                  # benchmark compatibility runners, eval, data, training
  AgentFugue/           # multi-agent compatibility runners and aggregation wrappers
  third_party/AggAgent/ # bundled aggregation dependency
  examples/             # local env/config examples
```

`SAM` and `AgentFugue` remain in the repository so existing benchmark scripts,
training/data-processing utilities, and aggregation workflows keep working.
New user-facing code should import from `gizmo`, not from `gizmo_runtime`.

## Benchmark Data

Dataset aliases accepted by compatibility runners:

| Alias | Dataset | Tool mode |
| --- | --- | --- |
| `bcp` | BrowseCompPlus | local FAISS/corpus search |
| `bc` | BrowseComp | Serper + Jina Reader |
| `bc_zh` | BrowseCompZH | Serper + Jina Reader |
| `ws` | WideSearch | Serper + Jina Reader |
| `hle` | Humanity's Last Exam | Serper + Google Scholar + Jina Reader |

For BrowseCompPlus local retrieval, provide corpus and index paths:

```bash
CORPUS_DATA_PATH=/path/to/browsecomp-plus-corpus \
CORPUS_INDEX_PATH=/path/to/corpus_index_qwen_8B \
gizmo run bcp --family qwen --mode single
```

## Legacy Shell Wrappers

These remain available for exact benchmark workflows:

```bash
bash SAM/scripts/run_task.sh qwen bc
bash SAM/scripts/run_task_with_memory.sh qwen bc
bash SAM/scripts/run_task_multi_with_memory.sh bc
bash SAM/scripts/ablation.sh no_memory_tool qwen bc
bash AgentFugue/scripts/run_task.sh qwen bc
bash AgentFugue/scripts/run_fugue_agent.sh qwen bc
```

Public entrypoints use descriptive `memory` names and avoid historical version
suffixes.

## Evaluation And Aggregation

Direct evaluator:

```bash
python3 SAM/eval/eval.py \
  --benchmark bc \
  --input_file SAM/data/BrowseComp/results/eval_results.jsonl \
  --judge_model deepseek-v4-flash \
  --judge_base_url "$REASONING_MODEL_BASE_URL" \
  --judge_api_key "$REASONING_MODEL_API_KEY"
```

AggAgent is bundled under `third_party/AggAgent`:

```bash
bash AgentFugue/aggregate/run_browsecomp_aggagent.sh --dry_run
INPUT_DIR=/path/to/run/aggagent bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
```

Use `AGGAGENT_ROOT=/path/to/AggAgent` to override the bundled dependency.

## Testing

```bash
python3 -m compileall -q gizmo gizmo_runtime SAM/inference AgentFugue/inference SAM/memory_ablation/inference
python3 -m unittest discover gizmo_runtime/tests
PYTHONPATH="$PWD" python3 -m gizmo doctor
PYTHONPATH="$PWD" python3 -m gizmo list
PYTHONPATH="$PWD" python3 -m gizmo run bc --family deepseek --mode single -- --help
PYTHONPATH="$PWD" python3 -m gizmo score bc result.jsonl -- --help
```

Network-dependent runs additionally require working Serper, Jina Reader, and
model endpoints.

## Development Notes

- New user-facing code belongs in `gizmo`.
- Low-level adapters belong in `gizmo_runtime`.
- Keep benchmark outputs under ignored `results/` and `logs/` directories.
- Do not hard-code API keys. Use environment variables or local untracked files.
- `third_party/AggAgent` is vendored; avoid editing it unless the aggregation
  dependency itself needs a patch.
