# AgentFugue AggAgent Aggregation

This directory contains wrappers for running the bundled AggAgent checkout in
`third_party/AggAgent` over AgentFugue or SAM trajectory logs.

## Default BrowseComp Run

Start the aggregation model first. The BrowseComp wrapper defaults to:

- model: `Qwen3.5-35B-A3B`
- API base: `http://localhost:8005/v1`
- strategy: `aggagent`
- input: `SAM/data/BrowseComp/logs`
- output: `AgentFugue/aggregate/output/browsecomp`

Run from the toolkit root:

```bash
bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
```

Use `INPUT_DIR=/path/to/run/aggagent` when aggregating a specific run directory.

## Strategies

LLM aggregation strategies:

```bash
STRATEGY=aggagent bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=solagg   bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=summagg  bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
```

Heuristic and evaluation baselines:

```bash
STRATEGY=pass      bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=mv        bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=wmv       bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=bon       bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=fewtool   bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=heuristic bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
STRATEGY=all       bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
```

Equivalent direct Python usage:

```bash
cd third_party/AggAgent
uv run python ../../AgentFugue/aggregate/aggregate_answers.py \
  --strategy aggagent \
  --input_dir /path/to/aggagent \
  --k 2
```

## Inputs

If your trajectory directory has this structure, pass the parent directory:

```text
some_run/aggagent/agent1/*.json
some_run/aggagent/agent2/*.json
```

```bash
INPUT_DIR=/path/to/some_run/aggagent \
bash AgentFugue/aggregate/run_browsecomp_aggagent.sh
```

You can also pass multiple flat directories directly to the Python CLI:

```bash
python AgentFugue/aggregate/aggregate_answers.py \
  --input_dir /path/to/agent1 \
  --input_dir /path/to/agent2 \
  --k 2
```

Useful smoke-test options:

```bash
bash AgentFugue/aggregate/run_browsecomp_aggagent.sh --dry_run
bash AgentFugue/aggregate/run_browsecomp_aggagent.sh --max_items 3
```

Set `SCORE=1` to run judge scoring after aggregation. Set `API_KEY` and
`JUDGE_API_KEY` only when the selected endpoints require authentication.
