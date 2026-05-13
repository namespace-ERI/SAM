#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
API_KEYS_CSV="${API_KEYS_CSV:-}"

API_KEY_ARGS=()
if [[ -n "$API_KEYS_CSV" ]]; then
  IFS=',' read -r -a API_KEYS <<<"$API_KEYS_CSV"
  for key in "${API_KEYS[@]}"; do
    key="$(printf '%s' "$key" | xargs)"
    if [[ -n "$key" ]]; then
      API_KEY_ARGS+=(--api-key "$key")
    fi
  done
fi

"$PYTHON_BIN" "$SCRIPT_DIR/build_openseeker_memory_pages.py" \
  --model gpt-5.4 \
  --base-url https://aigc.x-see.cn/v1 \
  "${API_KEY_ARGS[@]}" \
  --workers 4 \
  --window-size 65536 \
  --reuse-cache-dir "$SAM_ROOT/data_process/sft/outputs/memory_page_sft_20260403_170655" \
  --output-dir "$SAM_ROOT/data_process/rl/outputs/openseeker_memory_pages_run1" \
  "$@"
