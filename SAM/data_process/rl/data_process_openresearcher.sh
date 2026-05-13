#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_PATH="$SCRIPT_DIR/build_openseeker_memory_pages.py"
INPUT_JSONL="${INPUT_JSONL:-$SAM_ROOT/data_process/rl/rl_data/openresearcher_correct_trajectories.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$SAM_ROOT/data_process/rl/outputs/openresearcher_memory_pages_run1}"
MODEL_NAME="${MODEL_NAME:-gpt-5.4}"
BASE_URL="${BASE_URL:-https://aigc.x-see.cn/v1}"
WORKERS="${WORKERS:-4}"
WINDOW_SIZE="${WINDOW_SIZE:-65536}"
JOB_NAME="${JOB_NAME:-openresearcher_memory_pages}"
API_KEYS_CSV="${API_KEYS_CSV:-}"

API_KEY_ARGS=()
if [[ -n "$API_KEYS_CSV" ]]; then
  IFS=',' read -r -a API_KEYS <<< "$API_KEYS_CSV"
  for key in "${API_KEYS[@]}"; do
    key="$(printf '%s' "$key" | xargs)"
    if [[ -n "$key" ]]; then
      API_KEY_ARGS+=(--api-key "$key")
    fi
  done
else
  echo "Set API_KEYS_CSV to one or more comma-separated API keys for generation." >&2
fi

"$PYTHON_BIN" "$SCRIPT_PATH" \
  --input-jsonl "$INPUT_JSONL" \
  --model "$MODEL_NAME" \
  --job-name "$JOB_NAME" \
  --base-url "$BASE_URL" \
  "${API_KEY_ARGS[@]}" \
  --workers "$WORKERS" \
  --window-size "$WINDOW_SIZE" \
  --disable-reuse-cache \
  --output-dir "$OUTPUT_DIR" \
  "$@"
