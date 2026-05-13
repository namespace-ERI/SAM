#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
AGGAGENT_ROOT="${AGGAGENT_ROOT:-$TOOLKIT_ROOT/third_party/AggAgent}"
INPUT_DIR="${INPUT_DIR:-$PROJECT_ROOT/aggagent_mem_2}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/output/mem_2}"

MODEL="${MODEL:-deepseek-v4-flash}"
API_BASE="${API_BASE:-https://aigc.x-see.cn/v1}"
API_KEY="${API_KEY:-}"
STRATEGY="${STRATEGY:-heuristic}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-2025-04-14}"
JUDGE_API_BASE="${JUDGE_API_BASE:-$API_BASE}"
JUDGE_API_KEY="${JUDGE_API_KEY:-}"
TASK="${TASK:-hle}"
K="${K:-2}"
MAX_WORKERS="${MAX_WORKERS:-16}"

UV_BIN="${UV_BIN:-$(command -v uv || true)}"
if [[ -z "$UV_BIN" ]]; then
  echo "uv not found. Set UV_BIN=/path/to/uv or add uv to PATH." >&2
  exit 127
fi

cd "$AGGAGENT_ROOT"

"$UV_BIN" run python "$SCRIPT_DIR/aggregate_answers.py" \
  --aggagent_root "$AGGAGENT_ROOT" \
  --input_dir "$INPUT_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --model "$MODEL" \
  --api_base "$API_BASE" \
  ${API_KEY:+--api_key "$API_KEY"} \
  --judge_model "$JUDGE_MODEL" \
  --judge_api_base "$JUDGE_API_BASE" \
  ${JUDGE_API_KEY:+--judge_api_key "$JUDGE_API_KEY"} \
  --task "$TASK" \
  --strategy "$STRATEGY" \
  --k "$K" \
  --max_workers "$MAX_WORKERS" \
  "$@"
