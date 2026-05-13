#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
ABLATION_ROOT="$SCRIPT_DIR"
MAIN_INFERENCE_DIR="$PROJECT_ROOT/inference"
PYTHONPATH_PREFIX="$ABLATION_ROOT/inference:$MAIN_INFERENCE_DIR:$TOOLKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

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
    qwen:bcp|qwen:ws) echo "http://localhost:8001/v1" ;;
    qwen:bc_zh|qwen:bc-zh|qwen:browsecomp_zh|qwen:browsecomp-zh|qwen:browsecompzh) echo "http://localhost:8005/v1" ;;
    qwen:bc|qwen:hle) echo "http://localhost:8005/v1" ;;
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
  if [[ -n "${AUXILIARY_MODEL:-}" ]]; then
    echo "${AUXILIARY_MODEL}"
    return
  fi

  case "${MODEL_FAMILY,,}" in
    glm) echo "Qwen3-30B-A3B" ;;
    *) echo "Qwen3-30B-A3B-Instruct-2507" ;;
  esac
}

default_auxiliary_base_url() {
  if [[ -n "${AUXILIARY_MODEL_BASE_URL:-}" ]]; then
    echo "${AUXILIARY_MODEL_BASE_URL}"
    return
  fi

  case "${MODEL_FAMILY,,}" in
    glm) echo "http://localhost:8002/v1" ;;
    *) echo "http://172.24.77.60:8002/v1" ;;
  esac
}

default_auxiliary_api_key() {
  echo "${AUXILIARY_MODEL_API_KEY:-EMPTY}"
}

default_memory_model() {
  if [[ -n "${MEMORY_MODEL:-}" ]]; then
    echo "${MEMORY_MODEL}"
    return
  fi

  case "${MODEL_FAMILY,,}" in
    glm) echo "Qwen3.5-9B-SFT" ;;
    *) echo "Qwen3.5-9B" ;;
  esac
}

default_memory_base_url() {
  if [[ -n "${MEMORY_MODEL_BASE_URL:-}" ]]; then
    echo "${MEMORY_MODEL_BASE_URL}"
    return
  fi

  case "${MODEL_FAMILY,,}" in
    glm) echo "http://localhost:8006/v1" ;;
    *) echo "http://172.24.77.60:8003/v1" ;;
  esac
}

default_memory_api_key() {
  echo "${MEMORY_MODEL_API_KEY:-EMPTY}"
}

default_embed_api_url() {
  if [[ -n "${EMBED_API_URL:-}" ]]; then
    echo "${EMBED_API_URL}"
    return
  fi

  case "${MODEL_FAMILY,,}" in
    glm) echo "http://localhost:8010/v1" ;;
    *) echo "http://172.24.77.60:8010/v1" ;;
  esac
}

default_version() {
  if [[ -n "${VERSION:-}" ]]; then
    echo "${VERSION}"
    return
  fi

  case "${MODEL_FAMILY,,}:${DATASET,,}" in
    qwen:bcp) echo "single_qwen_with_mem_100_35B_context128k_page64k_v2sft_v1" ;;
    qwen:bc) echo "single_512_top5_qwen_gizmo_with_mem_v3_bc_200_with_mem_context128k_page64k" ;;
    qwen:bc_zh|qwen:bc-zh|qwen:browsecomp_zh|qwen:browsecomp-zh|qwen:browsecompzh) echo "single_512_top5_qwen_gizmo_with_mem_v3_bc_zh_200_with_mem_context128k_page64k" ;;
    qwen:ws) echo "single_512_top5_qwen_gizmo_with_mem_v3_ws_100_sft" ;;
    qwen:hle) echo "single_512_top5_qwen_gizmo_with_mem_v2_hle_eval500_sft" ;;
    glm:bcp) echo "single_512_top5_glm_with_mem_v2_100_context64k_page128k_base" ;;
    glm:hle) echo "single_512_top5_glm_gizmo_hle_eval500_with_mem_v2" ;;
    kimi:hle) echo "single_512_top5_kimi_gizmo_hle_eval500_with_mem_v2" ;;
    deepseek:hle) echo "single_512_top5_deepseek_gizmo_hle_eval500_with_mem_v2" ;;
    glm:*) echo "single_512_top5_glm_gizmo_${DATASET,,}_with_mem_v2" ;;
    kimi:*) echo "single_512_top5_kimi_gizmo_${DATASET,,}_with_mem_v2" ;;
    deepseek:*) echo "single_512_top5_deepseek_gizmo_${DATASET,,}_with_mem_v2" ;;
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
  --memory_model "$(default_memory_model)"
  --memory_model_base_url "$(default_memory_base_url)"
  --memory_model_api_key "$(default_memory_api_key)"
  --memory_prompt_max_pages "${MEMORY_PROMPT_MAX_PAGES:-10}"
  --version "$(default_version)"
)
if [[ -n "${LLM_TIMEOUT:-}" ]]; then
  COMMON_ARGS+=(--llm_timeout "$LLM_TIMEOUT")
elif [[ "${MODEL_FAMILY,,}" != "qwen" ]]; then
  COMMON_ARGS+=(--llm_timeout 600)
fi

cd "$ABLATION_ROOT/inference"

case "${DATASET,,}" in
  bcp)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task_with_mem_v2.py \
      --dataset bcp \
      "${COMMON_ARGS[@]}" \
      --embed_api_url "$(default_embed_api_url)" \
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
    python3 run_task_with_mem_v2.py \
      --dataset bc \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$PROJECT_ROOT/data/BrowseComp/eval_bc_100.jsonl}" \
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
    python3 run_task_with_mem_v2.py \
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
    python3 run_task_with_mem_v2.py \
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
    python3 run_task_with_mem_v2.py \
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
