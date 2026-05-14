# SAM Toolkit

SAM Toolkit is a runnable toolkit for long-horizon search agents, page-memory
context management, multi-agent orchestration, and benchmark evaluation. The
repository is organized around reusable packages and stable command-line
entrypoints rather than one-off paper scripts.

## What Is Included

- `Gizmo`: shared agent, tool, prompt, and context-manager building blocks.
- `SAM`: single-agent runners, page-memory runners, datasets, evaluation, and
  training/data-processing utilities.
- `AgentFugue`: multi-agent baselines: naive decomposition, swarm orchestration,
  and the shared page-memory `fugue_agent`.
- `third_party/AggAgent`: bundled aggregation dependency for multi-agent
  trajectory outputs.
- `sam_toolkit`: a small CLI layer for common run, eval, and environment checks.

## Repository Layout

```text
SAM-Toolkit/
  sam_toolkit/          # `sam-toolkit` CLI
  Gizmo/                # reusable agent and tool framework
  SAM/
    inference/          # single-agent and page-memory runners
    scripts/            # shell wrappers with dataset/model defaults
    memory_ablation/    # optional page-memory ablation runner
    eval/               # unified benchmark scorers
    data/               # lightweight benchmark files
    data_process/       # index/data builders
    training/           # SFT/RL utilities
  AgentFugue/           # multi-agent runners and aggregation wrappers
  third_party/AggAgent/ # bundled aggregation dependency
  examples/             # local env/config examples
```

## Install

Use Python 3.10 or newer. Editable install is the most convenient form during
development. If your system Python does not include pip, create or activate a normal
Python environment first:

```bash
cd SAM-Toolkit
python3 -m pip install -e .
```

If you do not install the package, set `PYTHONPATH` before running Python files
directly:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The shell wrappers set `PYTHONPATH` for their own subprocesses.

## API Keys And Endpoints

Online benchmark runs use official Serper and Jina Reader APIs:

```bash
export SERPER_API_KEY="..."      # SearchTool and, by default, GoogleScholarTool
export JINA_API_KEY="..."        # VisitTool / Jina Reader
export SCHOLAR_API_KEY="$SERPER_API_KEY"  # optional override for HLE scholar tool
```

Reasoning, auxiliary, embedding, and memory models use OpenAI-compatible
endpoints. Local vLLM-style endpoints can use `EMPTY` as the key.

Example DeepSeek-compatible endpoint:

```bash
export DEEPSEEK_API_KEY="..."
export DEEPSEEK_BASE_URL="https://aigc.x-see.cn/v1"
export REASONING_MODEL="deepseek-v4-flash"
```

See [examples/env.example](examples/env.example) for a copyable environment
template. Do not commit real secrets.

## CLI Quick Start

Check the environment:

```bash
sam-toolkit doctor
```

Run a single-agent online BrowseComp job:

```bash
sam-toolkit run bc --agent-family deepseek -- \
  --reasoning_model deepseek-v4-flash \
  --reasoning_model_base_url "$DEEPSEEK_BASE_URL" \
  --reasoning_model_api_key "$DEEPSEEK_API_KEY" \
  --question_workers 1
```

Run the page-memory single-agent runner:

```bash
sam-toolkit run bc --agent-family deepseek --mode single-memory -- \
  --reasoning_model deepseek-v4-flash \
  --reasoning_model_base_url "$DEEPSEEK_BASE_URL" \
  --reasoning_model_api_key "$DEEPSEEK_API_KEY" \
  --memory_model deepseek-v4-flash \
  --memory_model_base_url "$DEEPSEEK_BASE_URL" \
  --memory_model_api_key "$DEEPSEEK_API_KEY" \
  --question_workers 1
```

Run the page-memory multi-agent runner:

```bash
sam-toolkit run hle --mode multi-memory -- \
  --num_agents 2 \
  --agent_families deepseek,deepseek \
  --agent_models deepseek-v4-flash,deepseek-v4-flash \
  --agent_urls "$DEEPSEEK_BASE_URL,$DEEPSEEK_BASE_URL" \
  --agent_api_keys "$DEEPSEEK_API_KEY,$DEEPSEEK_API_KEY" \
  --memory_model deepseek-v4-flash \
  --memory_model_base_url "$DEEPSEEK_BASE_URL" \
  --memory_model_api_key "$DEEPSEEK_API_KEY" \
  --question_workers 1
```

The CLI forwards arguments after `--` to the underlying runner.

## Shell Wrappers

The shell wrappers remain available for reproducible benchmark launches:

```bash
# Single-agent baselines
bash SAM/scripts/run_task.sh qwen bc
bash SAM/scripts/run_task_with_discardtool.sh qwen bc
bash SAM/scripts/run_task_with_discardall.sh qwen bc
bash SAM/scripts/run_task_with_recentk.sh qwen bc
bash SAM/scripts/run_task_with_sum.sh qwen bc

# Page-memory runners
bash SAM/scripts/run_task_with_memory.sh qwen bc
bash SAM/scripts/run_task_multi_with_memory.sh bc

# Optional page-memory ablations
bash SAM/scripts/ablation.sh no_memory_tool qwen bc

# AgentFugue multi-agent runners
bash AgentFugue/scripts/run_task.sh qwen bc
MULTI_AGENT_SETTING=swarm_multi_agent bash AgentFugue/scripts/run_task.sh qwen bc
bash AgentFugue/scripts/run_fugue_agent.sh qwen bc
```

Public entrypoints use descriptive `memory` naming and avoid historical version
suffixes.

## Datasets

Dataset aliases accepted by the runners:

| Alias | Dataset | Tool mode | Default eval file |
| --- | --- | --- | --- |
| `bcp` | BrowseCompPlus | local FAISS/corpus search | `SAM/data/BrowseCompPlus/eval_full.jsonl` |
| `bc` | BrowseComp | Serper + Jina Reader | `SAM/data/BrowseComp/eval_bc_100.jsonl` or wrapper-specific sample |
| `bc_zh` | BrowseCompZH | Serper + Jina Reader | `SAM/data/BrowseCompZH/eval_bc_zh_200.jsonl` |
| `ws` | WideSearch | Serper + Jina Reader | `SAM/data/WideSearch/eval_100.jsonl` or `eval_full.jsonl` |
| `hle` | Humanity's Last Exam | Serper + Google Scholar + Jina Reader | `SAM/data/HLE/eval_100.jsonl` |

For BrowseCompPlus local retrieval, provide corpus and index paths when the
large artifacts are not present:

```bash
CORPUS_DATA_PATH=/path/to/browsecomp-plus-corpus \
CORPUS_INDEX_PATH=/path/to/corpus_index_qwen_8B \
bash SAM/scripts/run_task.sh qwen bcp
```

## Direct Python Entrypoints

All direct Python commands should run with the toolkit root on `PYTHONPATH`.

```bash
PYTHONPATH="$PWD" python3 SAM/inference/run_task.py --dataset bc --help
PYTHONPATH="$PWD" python3 SAM/inference/run_task_with_memory.py --dataset bc --help
PYTHONPATH="$PWD" python3 SAM/inference/run_task_multi_with_memory.py --dataset bc --help
PYTHONPATH="$PWD" python3 AgentFugue/inference/run_task.py --dataset bc --help
```

Core page-memory implementation files:

- [SAM/inference/single_agent_react_with_memory.py](SAM/inference/single_agent_react_with_memory.py)
- [SAM/inference/multi_agent_react_with_memory.py](SAM/inference/multi_agent_react_with_memory.py)
- [SAM/inference/MULTI_AGENT_WITH_MEMORY.md](SAM/inference/MULTI_AGENT_WITH_MEMORY.md)
- [AgentFugue/inference/fugue_agent.py](AgentFugue/inference/fugue_agent.py)

The copied ablation runner under
[SAM/memory_ablation](SAM/memory_ablation)
is intentionally separate from the main inference package so ablation-only
behavior does not leak into normal toolkit imports.

## Online Tools

`Gizmo.tools.SearchTool` calls Serper directly:

- endpoint: `https://google.serper.dev/search`
- auth: `X-API-KEY: $SERPER_API_KEY`
- payload key: `q`

`Gizmo.tools.GoogleScholarTool` calls:

- endpoint: `https://google.serper.dev/scholar`
- auth: `X-API-KEY: $SCHOLAR_API_KEY` or `$SERPER_API_KEY`

`Gizmo.tools.VisitTool` calls Jina Reader:

- endpoint pattern: `https://r.jina.ai/<target-url>`
- auth: `Authorization: Bearer $JINA_API_KEY`
- return format: markdown

The old rag proxy path has been removed from the toolkit code path.

## Evaluation

Unified QA-style evaluation:

```bash
sam-toolkit eval bc SAM/data/BrowseComp/results/eval_results.jsonl -- \
  --judge_model deepseek-v4-flash \
  --judge_base_url "$DEEPSEEK_BASE_URL" \
  --judge_api_key "$DEEPSEEK_API_KEY"
```

Direct evaluator usage:

```bash
python3 SAM/eval/eval.py \
  --benchmark bc \
  --input_file SAM/data/BrowseComp/results/eval_results.jsonl \
  --judge_model deepseek-v4-flash \
  --judge_base_url "$DEEPSEEK_BASE_URL" \
  --judge_api_key "$DEEPSEEK_API_KEY"
```

WideSearch uses the table scorer through the same `eval.py` entrypoint with
`--benchmark ws`.

## Aggregation

AggAgent is bundled under `third_party/AggAgent`, and the wrappers default to
that copy:

```bash
bash AgentFugue/aggregate/run_browsecomp_aggagent.sh --dry_run
INPUT_DIR=/path/to/run/aggagent bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
```

Use `AGGAGENT_ROOT=/path/to/AggAgent` to override the bundled dependency.

## Testing

Run the focused unit tests:

```bash
python3 -m unittest discover Gizmo/tests
```

Useful import and CLI smoke checks:

```bash
python3 -m compileall -q Gizmo SAM AgentFugue sam_toolkit
sam-toolkit doctor
PYTHONPATH="$PWD" python3 SAM/inference/run_task_with_memory.py --help
PYTHONPATH="$PWD" python3 AgentFugue/inference/run_task.py --help
```

Network-dependent runs additionally require working Serper, Jina Reader, and
model endpoints.

## Development Notes

- Keep public names stable and descriptive. New code should use `memory`
  naming, not historical version suffixes.
- Keep benchmark outputs under ignored `results/` and `logs/` directories.
- Do not hard-code API keys. Use environment variables or local untracked files.
- `third_party/AggAgent` is vendored; avoid editing it unless the aggregation
  dependency itself needs a patch.
