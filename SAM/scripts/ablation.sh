#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ABLATION_RUNNER="$SCRIPT_DIR/../memory_ablation/run_task_with_memory_ablation.sh"

print_usage() {
  echo "Usage: $0 [none|no_memory_tool|latest_page_summary|random_page_summary|full_content] [qwen|glm|kimi|deepseek] [bcp|bc|bc_zh|ws|hle] [extra args...]" >&2
  echo "Runs the page-memory ablation runner with one selected ablation mode." >&2
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  print_usage
  exit 0
fi

MODE="${1:-none}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$MODE" in
  none|no_memory_tool|latest_page_summary|random_page_summary|full_content) ;;
  *)
    print_usage
    exit 1
    ;;
esac

MODEL_FAMILY="${1:-qwen}"
if [[ $# -gt 0 ]]; then
  shift
fi

DATASET="${1:-bc}"
if [[ $# -gt 0 ]]; then
  shift
fi

exec "$ABLATION_RUNNER" "$MODEL_FAMILY" "$DATASET" \
  --memory_ablation_mode "$MODE" \
  --version "sam_${MODEL_FAMILY,,}_${DATASET,,}_memory_ablation_${MODE}" \
  "$@"
