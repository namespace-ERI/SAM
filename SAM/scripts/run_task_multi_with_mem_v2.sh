#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
PYTHONPATH_PREFIX="$TOOLKIT_ROOT:$PROJECT_ROOT/inference${PYTHONPATH:+:$PYTHONPATH}"
DEFAULT_RAG_API_KEY="${DEFAULT_RAG_API_KEY:-}"

print_usage() {
  echo "Usage: $0 [bcp|bc|bc_zh|ws|hle] [extra python args...]" >&2
  echo "Configure agents with AGENT_FAMILIES/AGENT_MODELS/AGENT_URLS/AGENT_API_KEYS." >&2
  echo "Supported families: qwen, glm, kimi, deepseek." >&2
  echo "For deepseek, pass AGENT_MODELS and AGENT_URLS, or REASONING_MODEL and REASONING_MODEL_BASE_URL." >&2
  echo "Example: AGENT_FAMILIES=deepseek,glm AGENT_MODELS=my-deepseek-v4,z-ai/glm-4.7 AGENT_URLS=https://my-router.example/v1,https://openrouter.ai/api/v1 AGENT_API_KEYS=\$DEEPSEEK_API_KEY,\$OPENROUTER_API_KEY $0 hle" >&2
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  print_usage
  exit 0
fi

DATASET="${1:-bcp}"
if [[ $# -gt 0 ]]; then
  shift
fi

EXTRA_ARGS=("$@")

count_csv() {
  local value="${1:-}"
  if [[ -z "$value" ]]; then
    echo 0
    return
  fi
  awk -F',' '{print NF}' <<<"$value"
}

lower_family() {
  local family="${1:-qwen}"
  echo "${family,,}"
}

default_model_for_family() {
  case "$(lower_family "$1")" in
    qwen) echo "Qwen3.5-35B-A3B" ;;
    glm) echo "glm-4.7" ;;
    kimi) echo "kimi2" ;;
    deepseek) echo "" ;;
    *) echo "Qwen3.5-35B-A3B" ;;
  esac
}

default_url_for_family() {
  case "$(lower_family "$1")" in
    qwen) echo "http://localhost:8001/v1" ;;
    glm) echo "${GLM_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
    kimi) echo "${KIMI_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
    deepseek) echo "${DEEPSEEK_BASE_URL:-${TRANSIT_BASE_URL:-}}" ;;
    *) echo "http://localhost:8001/v1" ;;
  esac
}

default_api_key_for_family() {
  case "$(lower_family "$1")" in
    qwen) echo "EMPTY" ;;
    glm) echo "${GLM_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}" ;;
    kimi) echo "${KIMI_API_KEY:-${MOONSHOT_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}}" ;;
    deepseek) echo "${DEEPSEEK_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}" ;;
    *) echo "EMPTY" ;;
  esac
}

default_csv_for_families() {
  local kind="$1"
  local families="$2"
  local output=""
  local family value
  IFS=',' read -ra _families <<<"$families"
  for family in "${_families[@]}"; do
    case "$kind" in
      model) value="$(default_model_for_family "$family")" ;;
      url) value="$(default_url_for_family "$family")" ;;
      api_key) value="$(default_api_key_for_family "$family")" ;;
      *) value="" ;;
    esac
    if [[ -z "$output" ]]; then
      output="$value"
    else
      output="${output},${value}"
    fi
  done
  echo "$output"
}

require_deepseek_model_and_url() {
  local families=",${AGENT_FAMILIES,,},"
  if [[ "$families" != *",deepseek,"* && "$families" != *",deepseek-v4,"* && "$families" != *",ds,"* ]]; then
    return
  fi

  if [[ -z "${AGENT_MODELS:-}" && -z "${REASONING_MODEL:-}" ]]; then
    echo "DeepSeek agents require explicit AGENT_MODELS or REASONING_MODEL." >&2
    exit 1
  fi
  if [[ -z "${AGENT_URLS:-}" && -z "${REASONING_MODEL_BASE_URL:-}" && -z "${DEEPSEEK_BASE_URL:-}" && -z "${TRANSIT_BASE_URL:-}" ]]; then
    echo "DeepSeek agents require explicit AGENT_URLS, REASONING_MODEL_BASE_URL, DEEPSEEK_BASE_URL, or TRANSIT_BASE_URL." >&2
    exit 1
  fi
}

PRIMARY_AGENT_FAMILY="$(lower_family "${AGENT_FAMILY:-qwen}")"
AGENT_FAMILIES="${AGENT_FAMILIES:-${PRIMARY_AGENT_FAMILY},${PRIMARY_AGENT_FAMILY}}"
require_deepseek_model_and_url
NUM_AGENTS="${NUM_AGENTS:-$(count_csv "$AGENT_FAMILIES")}"
if [[ "$NUM_AGENTS" -lt 1 || "$NUM_AGENTS" -gt 10 ]]; then
  echo "NUM_AGENTS must be between 1 and 10, got $NUM_AGENTS" >&2
  exit 1
fi

AGENT_MODELS="${AGENT_MODELS:-${REASONING_MODEL:-$(default_csv_for_families model "$AGENT_FAMILIES")}}"
AGENT_URLS="${AGENT_URLS:-${REASONING_MODEL_BASE_URL:-$(default_csv_for_families url "$AGENT_FAMILIES")}}"
AGENT_API_KEYS="${AGENT_API_KEYS:-${REASONING_MODEL_API_KEY:-$(default_csv_for_families api_key "$AGENT_FAMILIES")}}"

default_version() {
  if [[ -n "${VERSION:-}" ]]; then
    echo "${VERSION}"
    return
  fi

  case "${DATASET,,}" in
    hle) echo "multi_${NUM_AGENTS}agent_with_mem_v2_hle_eval500" ;;
    *) echo "multi_${NUM_AGENTS}agent_with_mem_v2_${DATASET,,}" ;;
  esac
}

COMMON_MULTI_ARGS=(
  --num_agents "$NUM_AGENTS"
  --agent_family "$PRIMARY_AGENT_FAMILY"
  --agent_families "$AGENT_FAMILIES"
  --reasoning_model "${REASONING_MODEL:-$(default_model_for_family "$PRIMARY_AGENT_FAMILY")}"
  --reasoning_model_base_url "${REASONING_MODEL_BASE_URL:-$(default_url_for_family "$PRIMARY_AGENT_FAMILY")}"
  --reasoning_model_api_key "${REASONING_MODEL_API_KEY:-$(default_api_key_for_family "$PRIMARY_AGENT_FAMILY")}"
  --agent_urls "$AGENT_URLS"
  --agent_models "$AGENT_MODELS"
  --agent_api_keys "$AGENT_API_KEYS"
  --reasoning_output_max_tokens "${REASONING_OUTPUT_MAX_TOKENS:-None}"
  --reasoning_effort "${REASONING_EFFORT:-high}"
  --context_window_tokens "${CONTEXT_WINDOW_TOKENS:-65536}"
  --context_management_tokens "${CONTEXT_MANAGEMENT_TOKENS:-65536}"
  --page_max_tokens "${PAGE_MAX_TOKENS:-131072}"
  --memory_tool_max_pages "${MEMORY_TOOL_MAX_PAGES:-5}"
  --auxiliary_model "${AUXILIARY_MODEL:-Qwen3-30B-A3B-Instruct-2507}"
  --auxiliary_model_base_url "${AUXILIARY_MODEL_BASE_URL:-http://localhost:8002/v1}"
  --auxiliary_model_api_key "${AUXILIARY_MODEL_API_KEY:-EMPTY}"
  --memory_model "${MEMORY_MODEL:-Qwen3.5-9B-SFT}"
  --memory_model_base_url "${MEMORY_MODEL_BASE_URL:-http://localhost:8003/v1}"
  --memory_model_api_key "${MEMORY_MODEL_API_KEY:-EMPTY}"
  --version "$(default_version)"
)

if [[ -n "${SHARED_MEMORY_MAX_TEAMMATE_PAGES:-}" ]]; then
  COMMON_MULTI_ARGS+=(--shared_memory_max_teammate_pages "$SHARED_MEMORY_MAX_TEAMMATE_PAGES")
fi
if [[ -n "${LLM_TIMEOUT:-}" ]]; then
  COMMON_MULTI_ARGS+=(--llm_timeout "$LLM_TIMEOUT")
fi
if [[ -n "${LLM_STREAM:-}" ]]; then
  case "${LLM_STREAM,,}" in
    1|true|yes|on) COMMON_MULTI_ARGS+=(--llm_stream) ;;
    0|false|no|off) COMMON_MULTI_ARGS+=(--no_llm_stream) ;;
    *) echo "LLM_STREAM must be true/false when set, got ${LLM_STREAM}" >&2; exit 1 ;;
  esac
fi

cd "$PROJECT_ROOT/inference"

case "${DATASET,,}" in
  bcp)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_multi_with_mem_v2.py \
      --dataset bcp \
      "${COMMON_MULTI_ARGS[@]}" \
      --embed_api_url "${EMBED_API_URL:-http://localhost:8010/v1}" \
      --embed_model "${EMBED_MODEL:-Qwen3-Embedding-8B}" \
      --embed_api_key "${EMBED_API_KEY:-EMPTY}" \
      --corpus_index_path "${CORPUS_INDEX_PATH:-$PROJECT_ROOT/data/BrowseCompPlus/corpus_index_qwen_8B}" \
      --corpus_data_path "${CORPUS_DATA_PATH:-$PROJECT_ROOT/data/BrowseCompPlus/corpus}" \
      --snippet_max_tokens "${SNIPPET_MAX_TOKENS:-512}" \
      --corpus_search_top_k "${CORPUS_SEARCH_TOP_K:-5}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  bc)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_multi_with_mem_v2.py \
      --dataset bc \
      "${COMMON_MULTI_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/BrowseComp/eval_bc_200.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/BrowseComp/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/BrowseComp/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-${DEFAULT_RAG_API_KEY:-}}}" \
      --jina_api_key "${JINA_API_KEY:-${DEFAULT_RAG_API_KEY:-}}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  bc_zh|bc-zh|browsecomp_zh|browsecomp-zh|browsecompzh)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_multi_with_mem_v2.py \
      --dataset bc_zh \
      "${COMMON_MULTI_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/BrowseCompZH/eval_bc_zh_200.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/BrowseCompZH/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/BrowseCompZH/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-${DEFAULT_RAG_API_KEY:-}}}" \
      --jina_api_key "${JINA_API_KEY:-${DEFAULT_RAG_API_KEY:-}}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  ws|widesearch|wide_search)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_multi_with_mem_v2.py \
      --dataset ws \
      "${COMMON_MULTI_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/WideSearch/eval_100.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/WideSearch/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/WideSearch/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-${DEFAULT_RAG_API_KEY:-}}}" \
      --jina_api_key "${JINA_API_KEY:-${DEFAULT_RAG_API_KEY:-}}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  hle)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_multi_with_mem_v2.py \
      --dataset hle \
      "${COMMON_MULTI_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/HLE/eval_500.jsonl}" \
      --results_dir "${RESULTS_DIR:-$PROJECT_ROOT/data/HLE/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$PROJECT_ROOT/data/HLE/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-${DEFAULT_RAG_API_KEY:-}}}" \
      --scholar_api_key "${SCHOLAR_API_KEY:-${SERPER_KEY_ID:-${DEFAULT_RAG_API_KEY:-}}}" \
      --jina_api_key "${JINA_API_KEY:-${DEFAULT_RAG_API_KEY:-}}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  *)
    print_usage
    exit 1
    ;;
esac
