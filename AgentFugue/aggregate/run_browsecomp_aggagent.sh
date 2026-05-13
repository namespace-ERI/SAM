#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
SAM_ROOT="$TOOLKIT_ROOT/SAM"
AGGAGENT_ROOT="${AGGAGENT_ROOT:-$TOOLKIT_ROOT/third_party/AggAgent}"
INPUT_DIR="${INPUT_DIR:-$SAM_ROOT/data/BrowseComp/logs}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/output/browsecomp}"

MODEL="${MODEL:-Qwen3.5-35B-A3B}"
API_BASE="${API_BASE:-http://localhost:8005/v1}"
API_KEY="${API_KEY:-}"
TASK="${TASK:-browsecomp}"
STRATEGY="${STRATEGY:-aggagent}"
K="${K:-1}"
MAX_WORKERS="${MAX_WORKERS:-2}"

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
  --task "$TASK" \
  --strategy "$STRATEGY" \
  --k "$K" \
  --max_workers "$MAX_WORKERS" \
  "$@"
