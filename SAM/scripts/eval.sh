#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

BENCHMARK="${BENCHMARK:-bc}"
INPUT_FILE="${INPUT_FILE:-$PROJECT_ROOT/data/BrowseComp/results/eval_results.jsonl}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-2025-04-14}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-https://aigc.x-see.cn/v1}"
JUDGE_API_KEY="${JUDGE_API_KEY:-}"
NUM_WORKERS="${NUM_WORKERS:-16}"

cd "$PROJECT_ROOT"

"$PYTHON_BIN" eval/eval.py \
  --benchmark "$BENCHMARK" \
  --input_file "$INPUT_FILE" \
  --judge_model "$JUDGE_MODEL" \
  --judge_base_url "$JUDGE_BASE_URL" \
  --judge_api_key "$JUDGE_API_KEY" \
  --num_workers "$NUM_WORKERS" \
  "$@"
