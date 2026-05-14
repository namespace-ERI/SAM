#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# AgentFugue editable launch script
#
# Edit the values in this top block directly. This script intentionally avoids
# env-var fallback machinery, so the exact run config is visible in one file.
# Extra CLI args passed to this script are appended to the Python command.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
SAM_ROOT="$TOOLKIT_ROOT/SAM"
GIZMO_ROOT="$TOOLKIT_ROOT"

# ---- Run shape ---------------------------------------------------------------

# Options: naive_multi_agent, swarm_multi_agent, fugue_agent
MULTI_AGENT_SETTING="fugue_agent"

# Options: bcp, bc, bc_zh, ws, hle
DATASET="bc"

# Used in result filenames. Leave as a concrete string for reproducibility.
VERSION="fugue_manual_bc"

RESUME=true
QUESTION_WORKERS=2
MAX_TIME_SECONDS=9000

# ---- Online tool keys --------------------------------------------------------

SERPER_API_KEY="${SERPER_API_KEY:-}"
SCHOLAR_API_KEY="${SCHOLAR_API_KEY:-${SERPER_API_KEY:-${SERPER_KEY_ID:-}}}"
JINA_API_KEY="${JINA_API_KEY:-}"
SEARCH_API_KEY="${SEARCH_API_KEY:-${SERPER_API_KEY:-}}"

# ---- Local BCP retrieval -----------------------------------------------------

EMBED_API_URL="http://localhost:8010/v1"
EMBED_MODEL="Qwen3-Embedding-8B"
EMBED_API_KEY="EMPTY"
CORPUS_INDEX_PATH="$SAM_ROOT/data/BrowseCompPlus/corpus_index_qwen_8B"
CORPUS_DATA_PATH="$SAM_ROOT/data/BrowseCompPlus/corpus"
SNIPPET_MAX_TOKENS=2048
CORPUS_SEARCH_TOP_K=5

# ---- Shared reasoning defaults ---------------------------------------------

REASONING_OUTPUT_MAX_TOKENS="None"
REASONING_EFFORT="high"
CONTEXT_WINDOW_TOKENS=65536
MAX_LLM_CALL_PER_RUN=150
LLM_TIMEOUT=120
LLM_STREAM=""  # "", "true", or "false"

AUXILIARY_MODEL="Qwen3-30B-A3B-Instruct-2507"
AUXILIARY_MODEL_BASE_URL="http://localhost:8002/v1"
AUXILIARY_MODEL_API_KEY="EMPTY"

# ---- Naive/swarm meta/sub config --------------------------------------------

# Used when MULTI_AGENT_SETTING is naive_multi_agent or swarm_multi_agent.
NUM_SUBAGENTS=2
SUBAGENT_WORKERS=2
SUBAGENT_REPORT_MAX_TOKENS=8192

META_AGENT_FAMILY="qwen"
META_REASONING_MODEL="Qwen3.5-35B-A3B"
META_REASONING_MODEL_BASE_URL="http://localhost:8001/v1"
META_REASONING_MODEL_API_KEY="EMPTY"
META_MAX_LLM_CALL_PER_RUN=50
META_CONTEXT_WINDOW_TOKENS=65536
META_REASONING_OUTPUT_MAX_TOKENS="None"

SUB_AGENT_FAMILY="qwen"
SUB_REASONING_MODEL="Qwen3.5-35B-A3B"
SUB_REASONING_MODEL_BASE_URL="http://localhost:8001/v1,http://localhost:8005/v1"
SUB_REASONING_MODEL_API_KEY="EMPTY"
SUB_MAX_LLM_CALL_PER_RUN=100
SUB_CONTEXT_WINDOW_TOKENS=131072
SUB_REASONING_OUTPUT_MAX_TOKENS="None"

# ---- Fugue agent team config -------------------------------------------------

# Edit these arrays to change fugue backbones. Their lengths must match.
# Examples:
#   AGENT_FAMILIES=(qwen glm kimi)
#   AGENT_MODELS=("Qwen3.5-35B-A3B" "glm-4.7" "kimi2")
#   AGENT_BASE_URLS=("http://localhost:8001/v1" "https://aigc.x-see.cn/v1" "http://localhost:8001/v1")
#   AGENT_API_KEYS=("EMPTY" "API_KEY_HERE" "EMPTY")
AGENT_FAMILIES=(qwen qwen)
AGENT_MODELS=("Qwen3.5-35B-A3B" "Qwen3.5-35B-A3B")
AGENT_BASE_URLS=("http://localhost:8001/v1" "http://localhost:8005/v1")
AGENT_API_KEYS=("EMPTY" "EMPTY")

# AGENT_FAMILIES=(qwen glm kimi)
# AGENT_MODELS=("Qwen3.5-35B-A3B" "glm-4.7" "kimi2")
# AGENT_BASE_URLS=("http://localhost:8001/v1" "https://aigc.x-see.cn/v1" "http://localhost:8001/v1")
# AGENT_API_KEYS=("EMPTY" "<SET_API_KEY>" "EMPTY")


MEMORY_MODEL="Qwen3.5-9B-RL"
MEMORY_MODEL_BASE_URL="http://localhost:8003/v1"
MEMORY_MODEL_API_KEY="EMPTY"
CONTEXT_MANAGEMENT_TOKENS=65536
PAGE_MAX_TOKENS=131072
MEMORY_TOOL_MAX_PAGES=5
# Set to "None" to keep and show all shared-memory pages for every agent.
SHARED_MEMORY_MAX_PAGES_PER_AGENT=5

# =============================================================================
# End of editable config
# =============================================================================

EXTRA_ARGS=("$@")

apply_cli_config_overrides() {
  local i arg next
  for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
    arg="${EXTRA_ARGS[$i]}"
    next="${EXTRA_ARGS[$((i + 1))]:-}"
    case "$arg" in
      --multi_agent_setting)
        [[ -n "$next" ]] && MULTI_AGENT_SETTING="$next"
        ;;
      --multi_agent_setting=*)
        MULTI_AGENT_SETTING="${arg#*=}"
        ;;
      --dataset|--eval_task)
        [[ -n "$next" ]] && DATASET="$next"
        ;;
      --dataset=*|--eval_task=*)
        DATASET="${arg#*=}"
        ;;
      --version)
        [[ -n "$next" ]] && VERSION="$next"
        ;;
      --version=*)
        VERSION="${arg#*=}"
        ;;
      --agent_families)
        [[ -n "$next" ]] && IFS=',' read -r -a AGENT_FAMILIES <<<"$next"
        ;;
      --agent_families=*)
        IFS=',' read -r -a AGENT_FAMILIES <<<"${arg#*=}"
        ;;
      --agent_models)
        [[ -n "$next" ]] && IFS=',' read -r -a AGENT_MODELS <<<"$next"
        ;;
      --agent_models=*)
        IFS=',' read -r -a AGENT_MODELS <<<"${arg#*=}"
        ;;
      --agent_urls)
        [[ -n "$next" ]] && IFS=',' read -r -a AGENT_BASE_URLS <<<"$next"
        ;;
      --agent_urls=*)
        IFS=',' read -r -a AGENT_BASE_URLS <<<"${arg#*=}"
        ;;
      --agent_api_keys)
        [[ -n "$next" ]] && IFS=',' read -r -a AGENT_API_KEYS <<<"$next"
        ;;
      --agent_api_keys=*)
        IFS=',' read -r -a AGENT_API_KEYS <<<"${arg#*=}"
        ;;
    esac
  done
}

apply_cli_config_overrides

join_by_comma() {
  local joined=""
  local item
  for item in "$@"; do
    if [[ -z "$joined" ]]; then
      joined="$item"
    else
      joined="${joined},${item}"
    fi
  done
  echo "$joined"
}

assert_same_length() {
  local expected="$1"
  local name="$2"
  local actual="$3"
  if [[ "$actual" -ne "$expected" ]]; then
    echo "Config error: $name has length $actual, expected $expected." >&2
    exit 1
  fi
}

bool_arg() {
  case "${1,,}" in
    true|1|yes|on) return 0 ;;
    false|0|no|off) return 1 ;;
    *) echo "Config error: expected boolean true/false, got '$1'." >&2; exit 1 ;;
  esac
}

case "$MULTI_AGENT_SETTING" in
  naive_multi_agent|swarm_multi_agent|fugue_agent) ;;
  *) echo "Config error: unsupported MULTI_AGENT_SETTING=$MULTI_AGENT_SETTING" >&2; exit 1 ;;
esac

case "$DATASET" in
  bcp|bc|bc_zh|bc-zh|browsecomp_zh|browsecomp-zh|browsecompzh|ws|widesearch|wide_search|hle) ;;
  *) echo "Config error: unsupported DATASET=$DATASET" >&2; exit 1 ;;
esac

COMMON_ARGS=(
  --multi_agent_setting "$MULTI_AGENT_SETTING"
  --reasoning_output_max_tokens "$REASONING_OUTPUT_MAX_TOKENS"
  --reasoning_effort "$REASONING_EFFORT"
  --context_window_tokens "$CONTEXT_WINDOW_TOKENS"
  --max_llm_call_per_run "$MAX_LLM_CALL_PER_RUN"
  --max_time_seconds "$MAX_TIME_SECONDS"
  --question_workers "$QUESTION_WORKERS"
  --auxiliary_model "$AUXILIARY_MODEL"
  --auxiliary_model_base_url "$AUXILIARY_MODEL_BASE_URL"
  --auxiliary_model_api_key "$AUXILIARY_MODEL_API_KEY"
  --version "$VERSION"
)

if bool_arg "$RESUME"; then
  COMMON_ARGS+=(--resume)
else
  COMMON_ARGS+=(--no_resume)
fi

if [[ -n "$LLM_TIMEOUT" ]]; then
  COMMON_ARGS+=(--llm_timeout "$LLM_TIMEOUT")
fi
if [[ -n "$LLM_STREAM" ]]; then
  if bool_arg "$LLM_STREAM"; then
    COMMON_ARGS+=(--llm_stream)
  else
    COMMON_ARGS+=(--no_llm_stream)
  fi
fi

if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
  NUM_AGENTS="${#AGENT_FAMILIES[@]}"
  assert_same_length "$NUM_AGENTS" "AGENT_MODELS" "${#AGENT_MODELS[@]}"
  assert_same_length "$NUM_AGENTS" "AGENT_BASE_URLS" "${#AGENT_BASE_URLS[@]}"
  assert_same_length "$NUM_AGENTS" "AGENT_API_KEYS" "${#AGENT_API_KEYS[@]}"
  if [[ "$NUM_AGENTS" -lt 1 || "$NUM_AGENTS" -gt 10 ]]; then
    echo "Config error: fugue_agent supports 1..10 agents, got $NUM_AGENTS." >&2
    exit 1
  fi

  COMMON_ARGS+=(
    --agent_family "${AGENT_FAMILIES[0]}"
    --reasoning_model "${AGENT_MODELS[0]}"
    --reasoning_model_base_url "${AGENT_BASE_URLS[0]}"
    --reasoning_model_api_key "${AGENT_API_KEYS[0]}"
    --num_agents "$NUM_AGENTS"
    --agent_families "$(join_by_comma "${AGENT_FAMILIES[@]}")"
    --agent_models "$(join_by_comma "${AGENT_MODELS[@]}")"
    --agent_urls "$(join_by_comma "${AGENT_BASE_URLS[@]}")"
    --agent_api_keys "$(join_by_comma "${AGENT_API_KEYS[@]}")"
    --memory_model "$MEMORY_MODEL"
    --memory_model_base_url "$MEMORY_MODEL_BASE_URL"
    --memory_model_api_key "$MEMORY_MODEL_API_KEY"
    --context_management_tokens "$CONTEXT_MANAGEMENT_TOKENS"
    --page_max_tokens "$PAGE_MAX_TOKENS"
    --memory_tool_max_pages "$MEMORY_TOOL_MAX_PAGES"
    --shared_memory_max_pages_per_agent "$SHARED_MEMORY_MAX_PAGES_PER_AGENT"
    --num_subagents 3
  )
else
  COMMON_ARGS+=(
    --agent_family "$META_AGENT_FAMILY"
    --reasoning_model "$META_REASONING_MODEL"
    --reasoning_model_base_url "$META_REASONING_MODEL_BASE_URL"
    --reasoning_model_api_key "$META_REASONING_MODEL_API_KEY"
    --num_subagents "$NUM_SUBAGENTS"
    --subagent_workers "$SUBAGENT_WORKERS"
    --subagent_report_max_tokens "$SUBAGENT_REPORT_MAX_TOKENS"
    --meta_agent_family "$META_AGENT_FAMILY"
    --meta_reasoning_model "$META_REASONING_MODEL"
    --meta_reasoning_model_base_url "$META_REASONING_MODEL_BASE_URL"
    --meta_reasoning_model_api_key "$META_REASONING_MODEL_API_KEY"
    --meta_max_llm_call_per_run "$META_MAX_LLM_CALL_PER_RUN"
    --meta_context_window_tokens "$META_CONTEXT_WINDOW_TOKENS"
    --meta_reasoning_output_max_tokens "$META_REASONING_OUTPUT_MAX_TOKENS"
    --sub_agent_family "$SUB_AGENT_FAMILY"
    --sub_reasoning_model "$SUB_REASONING_MODEL"
    --sub_reasoning_model_base_url "$SUB_REASONING_MODEL_BASE_URL"
    --sub_reasoning_model_api_key "$SUB_REASONING_MODEL_API_KEY"
    --sub_max_llm_call_per_run "$SUB_MAX_LLM_CALL_PER_RUN"
    --sub_context_window_tokens "$SUB_CONTEXT_WINDOW_TOKENS"
    --sub_reasoning_output_max_tokens "$SUB_REASONING_OUTPUT_MAX_TOKENS"
  )
fi

cd "$PROJECT_ROOT/inference"

case "$DATASET" in
  bcp)
    DATASET_ARGS=(
      --dataset bcp
      --embed_api_url "$EMBED_API_URL"
      --embed_model "$EMBED_MODEL"
      --embed_api_key "$EMBED_API_KEY"
      --corpus_index_path "$CORPUS_INDEX_PATH"
      --corpus_data_path "$CORPUS_DATA_PATH"
      --snippet_max_tokens "$SNIPPET_MAX_TOKENS"
      --corpus_search_top_k "$CORPUS_SEARCH_TOP_K"
    )
    ;;
  bc)
    DATASET_ARGS=(
      --dataset bc
      --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_200.jsonl"
      --results_dir "$SAM_ROOT/data/BrowseComp/results"
      --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs"
      --visit_max_content_tokens 95000
      --search_api_key "$SEARCH_API_KEY"
      --jina_api_key "$JINA_API_KEY"
    )
    ;;
  bc_zh|bc-zh|browsecomp_zh|browsecomp-zh|browsecompzh)
    DATASET_ARGS=(
      --dataset bc_zh
      --eval_data_path "$SAM_ROOT/data/BrowseCompZH/eval_bc_zh_200.jsonl"
      --results_dir "$SAM_ROOT/data/BrowseCompZH/results"
      --logs_base_dir "$SAM_ROOT/data/BrowseCompZH/logs"
      --visit_max_content_tokens 95000
      --search_api_key "$SEARCH_API_KEY"
      --jina_api_key "$JINA_API_KEY"
    )
    ;;
  ws|widesearch|wide_search)
    DATASET_ARGS=(
      --dataset ws
      --eval_data_path "$SAM_ROOT/data/WideSearch/eval_100.jsonl"
      --results_dir "$SAM_ROOT/data/WideSearch/results"
      --logs_base_dir "$SAM_ROOT/data/WideSearch/logs"
      --visit_max_content_tokens 95000
      --search_api_key "$SEARCH_API_KEY"
      --jina_api_key "$JINA_API_KEY"
    )
    ;;
  hle)
    DATASET_ARGS=(
      --dataset hle
      --eval_data_path "$SAM_ROOT/data/HLE/eval_500.jsonl"
      --results_dir "$SAM_ROOT/data/HLE/results"
      --logs_base_dir "$SAM_ROOT/data/HLE/logs"
      --visit_max_content_tokens 95000
      --search_api_key "$SEARCH_API_KEY"
      --scholar_api_key "$SCHOLAR_API_KEY"
      --jina_api_key "$JINA_API_KEY"
    )
    ;;
esac

echo "[AgentFugue] setting=$MULTI_AGENT_SETTING dataset=$DATASET version=$VERSION"
if [[ "$MULTI_AGENT_SETTING" == "fugue_agent" ]]; then
  echo "[AgentFugue] fugue agents=$NUM_AGENTS families=$(join_by_comma "${AGENT_FAMILIES[@]}")"
  echo "[AgentFugue] fugue models=$(join_by_comma "${AGENT_MODELS[@]}")"
  echo "[AgentFugue] fugue urls=$(join_by_comma "${AGENT_BASE_URLS[@]}")"
else
  echo "[AgentFugue] subagents=$NUM_SUBAGENTS subagent_workers=$SUBAGENT_WORKERS"
  echo "[AgentFugue] meta=${META_AGENT_FAMILY}:${META_REASONING_MODEL}@${META_REASONING_MODEL_BASE_URL}"
  echo "[AgentFugue] sub=${SUB_AGENT_FAMILY}:${SUB_REASONING_MODEL}@${SUB_REASONING_MODEL_BASE_URL}"
fi

PYTHONPATH="$GIZMO_ROOT:$PROJECT_ROOT/inference${PYTHONPATH:+:$PYTHONPATH}" \
python3 run_task.py \
  "${DATASET_ARGS[@]}" \
  "${COMMON_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
