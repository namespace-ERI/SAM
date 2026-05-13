#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
PYTHONPATH_PREFIX="$TOOLKIT_ROOT:$PROJECT_ROOT/inference${PYTHONPATH:+:$PYTHONPATH}"

print_usage() {
  echo "Usage: $0 [qwen|glm|kimi|deepseek] [bcp|bc|bc_zh|ws|hle] [extra python args...]" >&2
  echo "For deepseek, set REASONING_MODEL and REASONING_MODEL_BASE_URL explicitly." >&2
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  print_usage
  exit 0
fi

MODEL_FAMILY="${1:-qwen}"
if [[ $# -gt 0 ]]; then
  shift
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  print_usage
  exit 0
fi

DATASET="${1:-bcp}"
if [[ $# -gt 0 ]]; then
  shift
fi

EXTRA_ARGS=("$@")

case "${MODEL_FAMILY,,}" in
  qwen|glm|kimi|deepseek) ;;
  *)
    print_usage
    exit 1
    ;;
esac

DEFAULT_RAG_API_KEY="${DEFAULT_RAG_API_KEY:-}"

default_reasoning_model() {
  if [[ -n "${REASONING_MODEL:-}" ]]; then
    echo "${REASONING_MODEL}"
    return
  fi

  case "${MODEL_FAMILY,,}" in
    qwen) echo "Qwen3.5-35B-A3B" ;;
    glm) echo "glm-4.7" ;;
    kimi) echo "kimi2" ;;
    deepseek) echo "" ;;
  esac
}

default_reasoning_base_url() {
  if [[ -n "${REASONING_MODEL_BASE_URL:-}" ]]; then
    echo "${REASONING_MODEL_BASE_URL}"
    return
  fi

  case "${MODEL_FAMILY,,}:${DATASET,,}" in
    qwen:bcp) echo "http://localhost:8001/v1" ;;
    qwen:*) echo "http://localhost:8001/v1" ;;
    glm:*) echo "${GLM_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
    kimi:*) echo "${KIMI_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
    deepseek:*) echo "${DEEPSEEK_BASE_URL:-${TRANSIT_BASE_URL:-}}" ;;
  esac
}

default_reasoning_api_key() {
  if [[ -n "${REASONING_MODEL_API_KEY:-}" ]]; then
    echo "${REASONING_MODEL_API_KEY}"
    return
  fi

  case "${MODEL_FAMILY,,}" in
    qwen) echo "EMPTY" ;;
    glm) echo "${GLM_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}" ;;
    kimi) echo "${KIMI_API_KEY:-${MOONSHOT_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}}" ;;
    deepseek) echo "${DEEPSEEK_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}" ;;
  esac
}

has_extra_arg() {
  local flag="$1"
  local arg
  for arg in "${EXTRA_ARGS[@]}"; do
    if [[ "$arg" == "$flag" || "$arg" == "$flag="* ]]; then
      return 0
    fi
  done
  return 1
}

require_deepseek_model_and_url() {
  if [[ "${MODEL_FAMILY,,}" != "deepseek" ]]; then
    return 0
  fi
  if [[ -z "${REASONING_MODEL:-}" ]] && ! has_extra_arg "--reasoning_model"; then
    echo "DeepSeek requires explicit REASONING_MODEL or --reasoning_model." >&2
    exit 1
  fi
  if [[ -z "${REASONING_MODEL_BASE_URL:-}" && -z "${DEEPSEEK_BASE_URL:-}" && -z "${TRANSIT_BASE_URL:-}" ]] && ! has_extra_arg "--reasoning_model_base_url"; then
    echo "DeepSeek requires explicit REASONING_MODEL_BASE_URL, DEEPSEEK_BASE_URL, TRANSIT_BASE_URL, or --reasoning_model_base_url." >&2
    exit 1
  fi
}

default_auxiliary_model() {
  echo "${AUXILIARY_MODEL:-Qwen3-30B-A3B-Instruct-2507}"
}

default_auxiliary_base_url() {
  if [[ -n "${AUXILIARY_MODEL_BASE_URL:-}" ]]; then
    echo "${AUXILIARY_MODEL_BASE_URL}"
    return
  fi

  case "${DATASET,,}" in
    bcp) echo "http://localhost:8002/v1" ;;
    *) echo "http://172.24.77.60:8002/v1" ;;
  esac
}

default_auxiliary_api_key() {
  echo "${AUXILIARY_MODEL_API_KEY:-EMPTY}"
}

default_summary_model() {
  if [[ -n "${SUMMARY_MODEL:-}" ]]; then
    echo "${SUMMARY_MODEL}"
    return
  fi

  case "${MODEL_FAMILY,,}:${DATASET,,}" in
    qwen:bcp) echo "Qwen3.5-35B-A3B" ;;
    *) echo "" ;;
  esac
}

default_summary_base_url() {
  if [[ -n "${SUMMARY_MODEL_BASE_URL:-}" ]]; then
    echo "${SUMMARY_MODEL_BASE_URL}"
    return
  fi

  case "${MODEL_FAMILY,,}:${DATASET,,}" in
    qwen:bcp) echo "http://localhost:8005/v1" ;;
    *) echo "" ;;
  esac
}

default_summary_api_key() {
  if [[ -n "${SUMMARY_MODEL_API_KEY:-}" ]]; then
    echo "${SUMMARY_MODEL_API_KEY}"
    return
  fi

  case "${MODEL_FAMILY,,}:${DATASET,,}" in
    qwen:bcp) echo "EMPTY" ;;
    *) echo "" ;;
  esac
}

default_version() {
  if [[ -n "${VERSION:-}" ]]; then
    echo "${VERSION}"
    return
  fi

  case "${MODEL_FAMILY,,}:${DATASET,,}" in
    qwen:bcp) echo "single_512_top5_qwen_gizmo_with_sum_100_v8_35B_64k" ;;
    qwen:bc) echo "single_512_top5_qwen_gizmo_with_sum_bc_eval_bc_200" ;;
    qwen:bc_zh|qwen:bc-zh|qwen:browsecomp_zh|qwen:browsecomp-zh|qwen:browsecompzh) echo "single_512_top5_qwen_gizmo_with_sum_bc_zh_eval_bc_zh_200" ;;
    qwen:ws) echo "single_512_top5_qwen_gizmo_with_sum_ws_eval_100" ;;
    qwen:hle) echo "single_512_top5_qwen_gizmo_with_sum_hle_eval500" ;;
    glm:hle) echo "single_512_top5_glm_gizmo_with_sum_hle_eval500_base" ;;
    kimi:hle) echo "single_512_top5_kimi_gizmo_with_sum_hle_eval500_base" ;;
    deepseek:hle) echo "single_512_top5_deepseek_gizmo_with_sum_hle_eval500_base" ;;
    glm:*) echo "single_512_top5_glm_gizmo_with_sum_${DATASET,,}_base" ;;
    kimi:*) echo "single_512_top5_kimi_gizmo_with_sum_${DATASET,,}_base" ;;
    deepseek:*) echo "single_512_top5_deepseek_gizmo_with_sum_${DATASET,,}_base" ;;
  esac
}

require_deepseek_model_and_url

COMMON_ARGS=(
  --agent_family "${MODEL_FAMILY,,}"
  --reasoning_model "$(default_reasoning_model)"
  --reasoning_model_base_url "$(default_reasoning_base_url)"
  --reasoning_model_api_key "$(default_reasoning_api_key)"
  --reasoning_output_max_tokens "${REASONING_OUTPUT_MAX_TOKENS:-None}"
  --reasoning_effort "${REASONING_EFFORT:-high}"
  --context_management_tokens "${CONTEXT_MANAGEMENT_TOKENS:-65536}"
  --auxiliary_model "$(default_auxiliary_model)"
  --auxiliary_model_base_url "$(default_auxiliary_base_url)"
  --auxiliary_model_api_key "$(default_auxiliary_api_key)"
  --summary_model "$(default_summary_model)"
  --summary_model_base_url "$(default_summary_base_url)"
  --summary_model_api_key "$(default_summary_api_key)"
  --version "$(default_version)"
)
if [[ -n "${LLM_TIMEOUT:-}" ]]; then
  COMMON_ARGS+=(--llm_timeout "$LLM_TIMEOUT")
elif [[ "${MODEL_FAMILY,,}" != "qwen" ]]; then
  COMMON_ARGS+=(--llm_timeout 600)
fi

cd "$PROJECT_ROOT/inference"

case "${DATASET,,}" in
  bcp)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_with_sum.py \
      --dataset bcp \
      "${COMMON_ARGS[@]}" \
      --embed_api_url "${EMBED_API_URL:-http://localhost:8010/v1}" \
      --embed_model "${EMBED_MODEL:-Qwen3-Embedding-8B}" \
      --embed_api_key "${EMBED_API_KEY:-EMPTY}" \
      --corpus_index_path "${CORPUS_INDEX_PATH:-$PROJECT_ROOT/data/BrowseCompPlus/corpus_index_qwen_8B}" \
      --corpus_data_path "${CORPUS_DATA_PATH:-$PROJECT_ROOT/data/BrowseCompPlus/corpus}" \
      --snippet_max_tokens "${SNIPPET_MAX_TOKENS:-512}" \
      --corpus_search_top_k "${CORPUS_SEARCH_TOP_K:-5}" \
      "${EXTRA_ARGS[@]}"
    ;;
  bc)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_with_sum.py \
      --dataset bc \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/BrowseComp/eval_bc_200.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/BrowseComp/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/BrowseComp/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-$DEFAULT_RAG_API_KEY}}" \
      --jina_api_key "${JINA_API_KEY:-$DEFAULT_RAG_API_KEY}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  bc_zh|bc-zh|browsecomp_zh|browsecomp-zh|browsecompzh)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_with_sum.py \
      --dataset bc_zh \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/BrowseCompZH/eval_bc_zh_200.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/BrowseCompZH/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/BrowseCompZH/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-$DEFAULT_RAG_API_KEY}}" \
      --jina_api_key "${JINA_API_KEY:-$DEFAULT_RAG_API_KEY}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  ws|widesearch|wide_search)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_with_sum.py \
      --dataset ws \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/WideSearch/eval_full.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/WideSearch/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/WideSearch/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-$DEFAULT_RAG_API_KEY}}" \
      --jina_api_key "${JINA_API_KEY:-$DEFAULT_RAG_API_KEY}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  hle)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_with_sum.py \
      --dataset hle \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/HLE/eval_100.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/HLE/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/HLE/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-$DEFAULT_RAG_API_KEY}}" \
      --scholar_api_key "${SCHOLAR_API_KEY:-${SERPER_KEY_ID:-$DEFAULT_RAG_API_KEY}}" \
      --jina_api_key "${JINA_API_KEY:-$DEFAULT_RAG_API_KEY}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  *)
    print_usage
    exit 1
    ;;
esac
