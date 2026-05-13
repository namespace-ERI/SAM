# SAM Toolkit

SAM Toolkit is the unified repository for:

- `SAM`: the renamed single-agent long-horizon scaffold including the context-management strategies, dataset runners, evaluation scripts, and training/data-processing utilities.
- `AgentFugue`: the multi-agent extension with naive, swarm, and fugue-style multi-agent runners.
- `Gizmo`: the underlying agent framework used by both SAM and AgentFugue.
- `third_party/AggAgent`: bundled answer aggregation utilities for multi-agent trajectory outputs.

Runtime outputs such as large result directories, logs, caches, and virtual environments are intentionally not bundled. The lightweight benchmark eval files are kept under `SAM/data`, while large local corpora and model checkpoints should be supplied through environment variables.

## Layout

```text
SAM-Toolkit/
  SAM/                  # single-agent runners, datasets, eval, training, data processing
  AgentFugue/           # multi-agent runners and aggregation wrappers
  Gizmo/                # shared agent framework package
  third_party/AggAgent/ # bundled aggregation dependency
```

## Environment

Use the toolkit root on `PYTHONPATH` when running Python directly:

```bash
cd /share/project/yuyang/SAM-Toolkit
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The shell wrappers set this automatically. API keys are never hard-coded in the toolkit. Set the relevant environment variables before online runs, for example:

```bash
export DEFAULT_RAG_API_KEY=...
export JINA_API_KEY=...
export SERPER_API_KEY=...
export SERPER_KEY_ID=...
export GLM_API_KEY=...
export DEEPSEEK_API_KEY=...
```

Local Qwen/vLLM endpoints can continue to use `EMPTY` as the API key.

## Single-Agent SAM

Run the default single-agent scaffold:

```bash
bash SAM/scripts/run_task.sh qwen bc
```

Run context-management variants:

```bash
bash SAM/scripts/run_task_with_discardtool.sh qwen bc
bash SAM/scripts/run_task_with_recentk.sh qwen bc
bash SAM/scripts/run_task_with_sum.sh qwen bc
bash SAM/scripts/run_task_with_mem_v2.sh qwen bc
```

Run the multi-agent memory-v2 SAM baseline:

```bash
bash SAM/scripts/run_task_multi_with_mem_v2.sh bc
```

Supported dataset aliases include `bcp`, `bc`, `bc_zh`, `ws`, and `hle`.

For BrowseCompPlus local retrieval, provide corpus/index paths when the bundled placeholders are not present:

```bash
CORPUS_DATA_PATH=/path/to/browsecomp-plus-corpus \
CORPUS_INDEX_PATH=/path/to/corpus_index_qwen_8B \
bash SAM/scripts/run_task.sh qwen bcp
```

## Multi-Agent AgentFugue

Run the default naive multi-agent setting:

```bash
bash AgentFugue/scripts/run_task.sh qwen bc
```

Run swarm or fugue settings:

```bash
MULTI_AGENT_SETTING=swarm_multi_agent bash AgentFugue/scripts/run_task.sh qwen bc
bash AgentFugue/scripts/run_fugue_agent.sh qwen bc
```

`fugue_agent` accepts `NUM_AGENTS`, `AGENT_FAMILIES`, `AGENT_MODELS`,
`AGENT_URLS`, `AGENT_API_KEYS`, and memory-v2 controls such as
`MEMORY_MODEL`, `MEMORY_MODEL_BASE_URL`, `CONTEXT_MANAGEMENT_TOKENS`, and
`PAGE_MAX_TOKENS`.

## Aggregation

AggAgent is bundled under `third_party/AggAgent`, and the wrappers default to that copy:

```bash
bash AgentFugue/aggregate/run_browsecomp_aggagent.sh --dry_run
INPUT_DIR=/path/to/run/aggagent bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
```

Use `AGGAGENT_ROOT=/path/to/AggAgent` to override the bundled dependency.

## Evaluation

Unified QA-style evaluation:

```bash
python SAM/eval/eval.py \
  --benchmark bc \
  --input_file SAM/data/BrowseComp/results/eval_results.jsonl \
  --judge_model gpt-4.1-2025-04-14 \
  --judge_base_url https://example/v1 \
  --judge_api_key "$JUDGE_API_KEY"
```

WideSearch uses the table scorer through the same `eval.py` entrypoint with `--benchmark ws`.

## Notes

- Public paths and commands use `SAM`; legacy source names were normalized during the migration.
- The wrappers resolve paths from their own location, so the toolkit can be moved as a single directory.
- Large runtime directories remain ignored by `.gitignore`; keep generated results/logs outside version control.
