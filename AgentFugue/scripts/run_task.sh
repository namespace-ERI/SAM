#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
SAM_ROOT="$TOOLKIT_ROOT/SAM"
PYTHONPATH_PREFIX="$TOOLKIT_ROOT:$PROJECT_ROOT/inference${PYTHONPATH:+:$PYTHONPATH}"
MULTI_AGENT_SETTING="${MULTI_AGENT_SETTING:-naive_multi_agent}"

print_usage() {
  echo "Usage: $0 [qwen|glm|kimi|deepseek] [bcp|bc|bc_zh|ws|hle] [extra python args...]" >&2
  echo "Runs naive_multi_agent by default. Set MULTI_AGENT_SETTING=swarm_multi_agent or fugue_agent, or pass --multi_agent_setting." >&2
  echo "For deepseek, set REASONING_MODEL and REASONING_MODEL_BASE_URL explicitly." >&2
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  print_usage
  exit 0
fi

MODEL_FAMILY="${1:-${AGENT_FAMILY:-qwen}}"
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

for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
  case "${EXTRA_ARGS[$i]}" in
    --multi_agent_setting)
      if (( i + 1 < ${#EXTRA_ARGS[@]} )); then
        MULTI_AGENT_SETTING="${EXTRA_ARGS[$((i + 1))]}"
      fi
      ;;
    --multi_agent_setting=*)
      MULTI_AGENT_SETTING="${EXTRA_ARGS[$i]#--multi_agent_setting=}"
      ;;
  esac
done

case "$MULTI_AGENT_SETTING" in
  naive_multi_agent|swarm_multi_agent|fugue_agent) ;;
  *)
    echo "Unsupported MULTI_AGENT_SETTING: $MULTI_AGENT_SETTING" >&2
    echo "Expected naive_multi_agent, swarm_multi_agent, or fugue_agent." >&2
    exit 1
    ;;
esac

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

  if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
    case "${MODEL_FAMILY,,}" in
      qwen) echo "http://localhost:8001/v1" ;;
      glm) echo "${GLM_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
      kimi) echo "${KIMI_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
      deepseek) echo "${DEEPSEEK_BASE_URL:-${TRANSIT_BASE_URL:-}}" ;;
    esac
    return
  fi

  case "${MODEL_FAMILY,,}:${DATASET,,}" in
    qwen:bcp) echo "http://localhost:8005/v1" ;;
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

default_model_for_family() {
  case "${1,,}" in
    qwen) echo "Qwen3.5-35B-A3B" ;;
    glm) echo "glm-4.7" ;;
    kimi) echo "kimi2" ;;
    deepseek) echo "" ;;
    *) echo "Qwen3.5-35B-A3B" ;;
  esac
}

default_url_for_family() {
  if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
    case "${1,,}" in
      qwen) echo "http://localhost:8001/v1" ;;
      glm) echo "${GLM_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
      kimi) echo "${KIMI_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
      deepseek) echo "${DEEPSEEK_BASE_URL:-${TRANSIT_BASE_URL:-}}" ;;
      *) echo "http://localhost:8001/v1" ;;
    esac
    return
  fi

  case "${1,,}:${DATASET,,}" in
    qwen:bcp) echo "http://localhost:8005/v1" ;;
    qwen:*) echo "http://localhost:8001/v1" ;;
    glm:*) echo "${GLM_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
    kimi:*) echo "${KIMI_BASE_URL:-${TRANSIT_BASE_URL:-http://localhost:8001/v1}}" ;;
    deepseek:*) echo "${DEEPSEEK_BASE_URL:-${TRANSIT_BASE_URL:-}}" ;;
    *) echo "http://localhost:8001/v1" ;;
  esac
}

default_api_key_for_family() {
  case "${1,,}" in
    qwen) echo "EMPTY" ;;
    glm) echo "${GLM_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}" ;;
    kimi) echo "${KIMI_API_KEY:-${MOONSHOT_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}}" ;;
    deepseek) echo "${DEEPSEEK_API_KEY:-${TRANSIT_API_KEY:-EMPTY}}" ;;
    *) echo "EMPTY" ;;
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
  local families=",${MODEL_FAMILY,,},"
  if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" && -n "${AGENT_FAMILIES:-}" ]]; then
    families=",${AGENT_FAMILIES,,},"
  fi
  if [[ "$families" != *",deepseek,"* && "$families" != *",deepseek-v4,"* && "$families" != *",ds,"* ]]; then
    return 0
  fi
  if [[ -z "${AGENT_MODELS:-}" && -z "${REASONING_MODEL:-}" ]] && ! has_extra_arg "--reasoning_model" && ! has_extra_arg "--agent_models"; then
    echo "DeepSeek requires explicit REASONING_MODEL or --reasoning_model." >&2
    exit 1
  fi
  if [[ -z "${AGENT_URLS:-}" && -z "${REASONING_MODEL_BASE_URL:-}" && -z "${DEEPSEEK_BASE_URL:-}" && -z "${TRANSIT_BASE_URL:-}" ]] && ! has_extra_arg "--reasoning_model_base_url" && ! has_extra_arg "--agent_urls"; then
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

  if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
    echo "http://localhost:8002/v1"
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

count_csv() {
  local value="${1:-}"
  if [[ -z "$value" ]]; then
    echo 0
    return
  fi
  awk -F',' '{print NF}' <<<"$value"
}

default_agent_csv_for_family() {
  local count="$1"
  local kind="$2"
  local families="${3:-}"
  local value=""
  local family item
  local family_list=()

  if [[ -n "$families" ]]; then
    IFS=',' read -ra family_list <<<"$families"
  fi

  for ((idx = 0; idx < count; idx++)); do
    family="${family_list[$idx]:-${MODEL_FAMILY,,}}"
    case "$kind" in
      family) item="${family,,}" ;;
      model) item="$(default_model_for_family "$family")" ;;
      url) item="$(default_url_for_family "$family")" ;;
      api_key) item="$(default_api_key_for_family "$family")" ;;
      *) item="" ;;
    esac
    if [[ -z "$value" ]]; then
      value="$item"
    else
      value="${value},${item}"
    fi
  done
  echo "$value"
}

default_version() {
  if [[ -n "${VERSION:-}" ]]; then
    echo "${VERSION}"
    return
  fi

  if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
    local agents="${FUGUE_NUM_AGENTS:-${NUM_AGENTS:-${NUM_SUBAGENTS:-3}}}"
    case "${DATASET,,}" in
      hle) echo "multi_${agents}agent_with_mem_v2_hle_eval500" ;;
      *) echo "multi_${agents}agent_with_mem_v2_${DATASET,,}" ;;
    esac
    return
  fi

  echo "${MULTI_AGENT_SETTING}_3sub_${MODEL_FAMILY,,}_${DATASET,,}"
}

require_deepseek_model_and_url

if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
  FUGUE_AGENT_FAMILIES="${AGENT_FAMILIES:-${MODEL_FAMILY,,},${MODEL_FAMILY,,}}"
  FUGUE_NUM_AGENTS="${NUM_AGENTS:-$(count_csv "$FUGUE_AGENT_FAMILIES")}"
  if [[ "$FUGUE_NUM_AGENTS" -lt 1 || "$FUGUE_NUM_AGENTS" -gt 10 ]]; then
    echo "NUM_AGENTS must be between 1 and 10, got $FUGUE_NUM_AGENTS" >&2
    exit 1
  fi
  FUGUE_AGENT_MODELS="${AGENT_MODELS:-${REASONING_MODEL:-$(default_agent_csv_for_family "$FUGUE_NUM_AGENTS" model "$FUGUE_AGENT_FAMILIES")}}"
  FUGUE_AGENT_URLS="${AGENT_URLS:-${REASONING_MODEL_BASE_URL:-$(default_agent_csv_for_family "$FUGUE_NUM_AGENTS" url "$FUGUE_AGENT_FAMILIES")}}"
  FUGUE_AGENT_API_KEYS="${AGENT_API_KEYS:-${REASONING_MODEL_API_KEY:-$(default_agent_csv_for_family "$FUGUE_NUM_AGENTS" api_key "$FUGUE_AGENT_FAMILIES")}}"
else
  FUGUE_NUM_AGENTS="${NUM_AGENTS:-${NUM_SUBAGENTS:-3}}"
  FUGUE_AGENT_FAMILIES="${AGENT_FAMILIES:-$(default_agent_csv_for_family "$FUGUE_NUM_AGENTS" family)}"
  FUGUE_AGENT_MODELS="${AGENT_MODELS:-$(default_agent_csv_for_family "$FUGUE_NUM_AGENTS" model "$FUGUE_AGENT_FAMILIES")}"
  FUGUE_AGENT_URLS="${AGENT_URLS:-$(default_agent_csv_for_family "$FUGUE_NUM_AGENTS" url "$FUGUE_AGENT_FAMILIES")}"
  FUGUE_AGENT_API_KEYS="${AGENT_API_KEYS:-$(default_agent_csv_for_family "$FUGUE_NUM_AGENTS" api_key "$FUGUE_AGENT_FAMILIES")}"
fi
COMMON_ARGS=(
  --multi_agent_setting "$MULTI_AGENT_SETTING"
  --agent_family "${MODEL_FAMILY,,}"
  --reasoning_model "$(default_reasoning_model)"
  --reasoning_model_base_url "$(default_reasoning_base_url)"
  --reasoning_model_api_key "$(default_reasoning_api_key)"
  --reasoning_output_max_tokens "${REASONING_OUTPUT_MAX_TOKENS:-None}"
  --reasoning_effort "${REASONING_EFFORT:-high}"
  --auxiliary_model "$(default_auxiliary_model)"
  --auxiliary_model_base_url "$(default_auxiliary_base_url)"
  --auxiliary_model_api_key "$(default_auxiliary_api_key)"
  --version "$(default_version)"
  --num_subagents "${NUM_SUBAGENTS:-3}"
)
if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
  COMMON_ARGS+=(
    --num_agents "$FUGUE_NUM_AGENTS"
    --agent_families "$FUGUE_AGENT_FAMILIES"
    --agent_models "$FUGUE_AGENT_MODELS"
    --agent_urls "$FUGUE_AGENT_URLS"
    --agent_api_keys "$FUGUE_AGENT_API_KEYS"
    --context_management_tokens "${CONTEXT_MANAGEMENT_TOKENS:-65536}"
    --page_max_tokens "${PAGE_MAX_TOKENS:-131072}"
    --memory_tool_max_pages "${MEMORY_TOOL_MAX_PAGES:-5}"
    --shared_memory_max_pages_per_agent "${SHARED_MEMORY_MAX_PAGES_PER_AGENT:-5}"
    --memory_model "${MEMORY_MODEL:-Qwen3.5-9B-SFT}"
    --memory_model_base_url "${MEMORY_MODEL_BASE_URL:-http://localhost:8003/v1}"
    --memory_model_api_key "${MEMORY_MODEL_API_KEY:-EMPTY}"
  )
fi
if [[ -n "${MAX_LLM_CALL_PER_RUN:-}" ]]; then
  COMMON_ARGS+=(--max_llm_call_per_run "$MAX_LLM_CALL_PER_RUN")
fi
if [[ -n "${CONTEXT_WINDOW_TOKENS:-}" ]]; then
  COMMON_ARGS+=(--context_window_tokens "$CONTEXT_WINDOW_TOKENS")
fi
if [[ -n "${META_MAX_LLM_CALL_PER_RUN:-}" ]]; then
  COMMON_ARGS+=(--meta_max_llm_call_per_run "$META_MAX_LLM_CALL_PER_RUN")
fi
if [[ -n "${SUB_MAX_LLM_CALL_PER_RUN:-}" ]]; then
  COMMON_ARGS+=(--sub_max_llm_call_per_run "$SUB_MAX_LLM_CALL_PER_RUN")
fi
if [[ -n "${META_CONTEXT_WINDOW_TOKENS:-}" ]]; then
  COMMON_ARGS+=(--meta_context_window_tokens "$META_CONTEXT_WINDOW_TOKENS")
fi
if [[ -n "${SUB_CONTEXT_WINDOW_TOKENS:-}" ]]; then
  COMMON_ARGS+=(--sub_context_window_tokens "$SUB_CONTEXT_WINDOW_TOKENS")
fi
if [[ -n "${LLM_TIMEOUT:-}" ]]; then
  COMMON_ARGS+=(--llm_timeout "$LLM_TIMEOUT")
elif [[ "$MULTI_AGENT_SETTING" != "fugue_agent" && "${MODEL_FAMILY,,}" != "qwen" ]]; then
  COMMON_ARGS+=(--llm_timeout 600)
fi
if [[ -n "${LLM_STREAM:-}" ]]; then
  case "${LLM_STREAM,,}" in
    1|true|yes|on) COMMON_ARGS+=(--llm_stream) ;;
    0|false|no|off) COMMON_ARGS+=(--no_llm_stream) ;;
    *) echo "LLM_STREAM must be true/false when set, got ${LLM_STREAM}" >&2; exit 1 ;;
  esac
fi

cd "$PROJECT_ROOT/inference"

case "${DATASET,,}" in
  bcp)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task.py \
      --dataset bcp \
      "${COMMON_ARGS[@]}" \
      --embed_api_url "${EMBED_API_URL:-http://localhost:8010/v1}" \
      --embed_model "${EMBED_MODEL:-Qwen3-Embedding-8B}" \
      --embed_api_key "${EMBED_API_KEY:-EMPTY}" \
      --corpus_index_path "${CORPUS_INDEX_PATH:-$SAM_ROOT/data/BrowseCompPlus/corpus_index_qwen_8B}" \
      --corpus_data_path "${CORPUS_DATA_PATH:-$SAM_ROOT/data/BrowseCompPlus/corpus}" \
      --snippet_max_tokens "${SNIPPET_MAX_TOKENS:-512}" \
      --corpus_search_top_k "${CORPUS_SEARCH_TOP_K:-5}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  bc)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task.py \
      --dataset bc \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$SAM_ROOT/data/BrowseComp/eval_bc_200.jsonl}" \
      --results_dir "${RESULTS_DIR:-$SAM_ROOT/data/BrowseComp/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$SAM_ROOT/data/BrowseComp/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-$DEFAULT_RAG_API_KEY}}" \
      --jina_api_key "${JINA_API_KEY:-$DEFAULT_RAG_API_KEY}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  bc_zh|bc-zh|browsecomp_zh|browsecomp-zh|browsecompzh)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task.py \
      --dataset bc_zh \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$SAM_ROOT/data/BrowseCompZH/eval_bc_zh_200.jsonl}" \
      --results_dir "${RESULTS_DIR:-$SAM_ROOT/data/BrowseCompZH/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$SAM_ROOT/data/BrowseCompZH/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-$DEFAULT_RAG_API_KEY}}" \
      --jina_api_key "${JINA_API_KEY:-$DEFAULT_RAG_API_KEY}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  ws|widesearch|wide_search)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task.py \
      --dataset ws \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$SAM_ROOT/data/WideSearch/eval_100.jsonl}" \
      --results_dir "${RESULTS_DIR:-$SAM_ROOT/data/WideSearch/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$SAM_ROOT/data/WideSearch/logs}" \
      --visit_max_content_tokens "${VISIT_MAX_CONTENT_TOKENS:-95000}" \
      --search_api_key "${SEARCH_API_KEY:-${SERPER_API_KEY:-$DEFAULT_RAG_API_KEY}}" \
      --jina_api_key "${JINA_API_KEY:-$DEFAULT_RAG_API_KEY}" \
      --question_workers "${QUESTION_WORKERS:-4}" \
      "${EXTRA_ARGS[@]}"
    ;;
  hle)
    PYTHONPATH="$PYTHONPATH_PREFIX" \
    python3 run_task.py \
      --dataset hle \
      "${COMMON_ARGS[@]}" \
      --eval_data_path "${EVAL_DATA_PATH:-$SAM_ROOT/data/HLE/eval_500.jsonl}" \
      --results_dir "${RESULTS_DIR:-$SAM_ROOT/data/HLE/results}" \
      --logs_base_dir "${LOGS_BASE_DIR:-$SAM_ROOT/data/HLE/logs}" \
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
