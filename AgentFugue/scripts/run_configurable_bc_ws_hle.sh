#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_CONFIGURABLE="$SCRIPT_DIR/run_configurable.sh"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLKIT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
SAM_ROOT="$TOOLKIT_ROOT/SAM"
RAG_API_KEY=""

EXTRA_ARGS=("$@")

QWEN_MODEL="Qwen3.5-35B-A3B"

DEEPSEEK_MODEL="deepseek-v4-flash"
DEEPSEEK_BASE_URL="https://aigc.x-see.cn/v1"
DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}"

DEEPSEEK_SWARM_ARGS=(
  --agent_family deepseek
  --reasoning_model "$DEEPSEEK_MODEL"
  --reasoning_model_base_url "$DEEPSEEK_BASE_URL"
  --reasoning_model_api_key "$DEEPSEEK_API_KEY"
  --meta_agent_family deepseek
  --meta_reasoning_model "$DEEPSEEK_MODEL"
  --meta_reasoning_model_base_url "$DEEPSEEK_BASE_URL"
  --meta_reasoning_model_api_key "$DEEPSEEK_API_KEY"
  --sub_agent_family deepseek
  --sub_reasoning_model "$DEEPSEEK_MODEL"
  --sub_reasoning_model_base_url "$DEEPSEEK_BASE_URL"
  --sub_reasoning_model_api_key "$DEEPSEEK_API_KEY"
)

FUGUE_2_FAMILIES="qwen,qwen"
FUGUE_2_MODELS="$QWEN_MODEL,$QWEN_MODEL"
FUGUE_2_URLS="http://localhost:8001/v1,http://localhost:8005/v1"
FUGUE_2_KEYS="EMPTY,EMPTY"

FUGUE_3_FAMILIES="qwen,qwen,qwen"
FUGUE_3_MODELS="$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL"
FUGUE_3_URLS="http://localhost:8001/v1,http://localhost:8005/v1,http://localhost:8005/v1"
FUGUE_3_KEYS="EMPTY,EMPTY,EMPTY"

FUGUE_5_FAMILIES="qwen,qwen,qwen,qwen,qwen"
FUGUE_5_MODELS="$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL"
FUGUE_5_URLS="http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8005/v1,http://localhost:8005/v1,http://localhost:8005/v1"
FUGUE_5_KEYS="EMPTY,EMPTY,EMPTY,EMPTY,EMPTY"

FUGUE_8_FAMILIES="qwen,qwen,qwen,qwen,qwen,qwen,qwen,qwen"
FUGUE_8_MODELS="$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL"
FUGUE_8_URLS="http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8005/v1,http://localhost:8005/v1,http://localhost:8005/v1,http://localhost:8005/v1"
FUGUE_8_KEYS="EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY"

FUGUE_10_FAMILIES="qwen,qwen,qwen,qwen,qwen,qwen,qwen,qwen,qwen,qwen"
FUGUE_10_MODELS="$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL,$QWEN_MODEL"
FUGUE_10_URLS="http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8001/v1,http://localhost:8005/v1,http://localhost:8005/v1,http://localhost:8005/v1,http://localhost:8005/v1,http://localhost:8005/v1"
FUGUE_10_KEYS="EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY,EMPTY"

# 1. Run BrowseComp with the editable naive_multi_agent config in run_configurable.sh.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting naive_multi_agent \
  --dataset bc \
  --version naive_manual_bc_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  "${EXTRA_ARGS[@]}"

# 2. Run WideSearch with the editable naive_multi_agent config in run_configurable.sh.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting naive_multi_agent \
  --dataset ws \
  --version naive_manual_ws_v1 \
  --eval_data_path "$SAM_ROOT/data/WideSearch/eval_100.jsonl" \
  --results_dir "$SAM_ROOT/data/WideSearch/results" \
  --logs_base_dir "$SAM_ROOT/data/WideSearch/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  "${EXTRA_ARGS[@]}"

# 3. Run HLE with the editable naive_multi_agent config in run_configurable.sh.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting naive_multi_agent \
  --dataset hle \
  --version naive_manual_hle_v1 \
  --eval_data_path "$SAM_ROOT/data/HLE/eval_100.jsonl" \
  --results_dir "$SAM_ROOT/data/HLE/results" \
  --logs_base_dir "$SAM_ROOT/data/HLE/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --scholar_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  "${EXTRA_ARGS[@]}"

# 4. Run BrowseComp with swarm_multi_agent and the same editable role config.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting swarm_multi_agent \
  --dataset bc \
  --version swarm_manual_bc_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  "${EXTRA_ARGS[@]}"

# 5. Run WideSearch with swarm_multi_agent and the same editable role config.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting swarm_multi_agent \
  --dataset ws \
  --version swarm_manual_ws_v1 \
  --eval_data_path "$SAM_ROOT/data/WideSearch/eval_100.jsonl" \
  --results_dir "$SAM_ROOT/data/WideSearch/results" \
  --logs_base_dir "$SAM_ROOT/data/WideSearch/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  "${EXTRA_ARGS[@]}"


# 7. Run BrowseComp with fugue_agent using 3 Qwen agents (8001:8005 = 1:2).
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting fugue_agent \
  --dataset bc \
  --version fugue_manual_bc_3agent_qwen_1x8001_2x8005_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  --agent_families "$FUGUE_3_FAMILIES" \
  --agent_models "$FUGUE_3_MODELS" \
  --agent_urls "$FUGUE_3_URLS" \
  --agent_api_keys "$FUGUE_3_KEYS" \
  "${EXTRA_ARGS[@]}"

# 8. Run BrowseComp with fugue_agent using 5 Qwen agents (8001:8005 = 2:3).
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting fugue_agent \
  --dataset bc \
  --version fugue_manual_bc_5agent_qwen_2x8001_3x8005_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  --agent_families "$FUGUE_5_FAMILIES" \
  --agent_models "$FUGUE_5_MODELS" \
  --agent_urls "$FUGUE_5_URLS" \
  --agent_api_keys "$FUGUE_5_KEYS" \
  --question_workers 2 \
  "${EXTRA_ARGS[@]}"

# 9. Run BrowseComp with fugue_agent using 8 Qwen agents (8001:8005 = 4:4).
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting fugue_agent \
  --dataset bc \
  --version fugue_manual_bc_8agent_qwen_4x8001_4x8005_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  --agent_families "$FUGUE_8_FAMILIES" \
  --agent_models "$FUGUE_8_MODELS" \
  --agent_urls "$FUGUE_8_URLS" \
  --agent_api_keys "$FUGUE_8_KEYS" \
  --question_workers 1 \
  "${EXTRA_ARGS[@]}"

# 6. Run BrowseComp/WideSearch/HLE with swarm_multi_agent using DeepSeek.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting swarm_multi_agent \
  --dataset bc \
  --version swarm_manual_bc_deepseek_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  "${DEEPSEEK_SWARM_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

# bash "$RUN_CONFIGURABLE" \
#   --multi_agent_setting swarm_multi_agent \
#   --dataset ws \
#   --version swarm_manual_ws_deepseek_v1 \
#   --eval_data_path "$SAM_ROOT/data/WideSearch/eval_100.jsonl" \
#   --results_dir "$SAM_ROOT/data/WideSearch/results" \
#   --logs_base_dir "$SAM_ROOT/data/WideSearch/logs" \
#   --visit_max_content_tokens 95000 \
#   --search_api_key "$RAG_API_KEY" \
#   --jina_api_key "$RAG_API_KEY" \
#   "${DEEPSEEK_SWARM_ARGS[@]}" \
#   "${EXTRA_ARGS[@]}"

# bash "$RUN_CONFIGURABLE" \
#   --multi_agent_setting swarm_multi_agent \
#   --dataset hle \
#   --version swarm_manual_hle_deepseek_v1 \
#   --eval_data_path "$SAM_ROOT/data/HLE/eval_100.jsonl" \
#   --results_dir "$SAM_ROOT/data/HLE/results" \
#   --logs_base_dir "$SAM_ROOT/data/HLE/logs" \
#   --visit_max_content_tokens 95000 \
#   --search_api_key "$RAG_API_KEY" \
#   --scholar_api_key "$RAG_API_KEY" \
#   --jina_api_key "$RAG_API_KEY" \
#   "${DEEPSEEK_SWARM_ARGS[@]}" \
#   "${EXTRA_ARGS[@]}"


# 11. Run BrowseComp with fugue_agent using 2 Qwen agents and 16k memory-write threshold.
# bash "$RUN_CONFIGURABLE" \
#   --multi_agent_setting fugue_agent \
#   --dataset bc \
#   --version fugue_manual_bc_2agent_qwen_1x8001_1x8005_mem16k_v1 \
#   --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
#   --results_dir "$SAM_ROOT/data/BrowseComp/results" \
#   --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
#   --visit_max_content_tokens 95000 \
#   --search_api_key "$RAG_API_KEY" \
#   --jina_api_key "$RAG_API_KEY" \
#   --agent_families "$FUGUE_2_FAMILIES" \
#   --agent_models "$FUGUE_2_MODELS" \
#   --agent_urls "$FUGUE_2_URLS" \
#   --agent_api_keys "$FUGUE_2_KEYS" \
#   --context_management_tokens 16384 \
#   --question_workers 2 \
#   "${EXTRA_ARGS[@]}"

# 12. Run BrowseComp with fugue_agent using 2 Qwen agents and 32k memory-write threshold.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting fugue_agent \
  --dataset bc \
  --version fugue_manual_bc_2agent_qwen_1x8001_1x8005_mem32k_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  --agent_families "$FUGUE_2_FAMILIES" \
  --agent_models "$FUGUE_2_MODELS" \
  --agent_urls "$FUGUE_2_URLS" \
  --agent_api_keys "$FUGUE_2_KEYS" \
  --context_management_tokens 32768 \
  --question_workers 2 \
  "${EXTRA_ARGS[@]}"

# 12.5. Run BrowseComp with fugue_agent using 2 Qwen agents and 128k memory-write threshold.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting fugue_agent \
  --dataset bc \
  --version fugue_manual_bc_2agent_qwen_1x8001_1x8005_mem96k_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  --agent_families "$FUGUE_2_FAMILIES" \
  --agent_models "$FUGUE_2_MODELS" \
  --agent_urls "$FUGUE_2_URLS" \
  --agent_api_keys "$FUGUE_2_KEYS" \
  --context_management_tokens 98304 \
  --context_window_tokens 131072 \
  --question_workers 2 \
  "${EXTRA_ARGS[@]}"

# 13. Run BrowseComp with fugue_agent using 2 Qwen agents and 128k memory-write threshold.
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting fugue_agent \
  --dataset bc \
  --version fugue_manual_bc_2agent_qwen_1x8001_1x8005_mem128k_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  --agent_families "$FUGUE_2_FAMILIES" \
  --agent_models "$FUGUE_2_MODELS" \
  --agent_urls "$FUGUE_2_URLS" \
  --agent_api_keys "$FUGUE_2_KEYS" \
  --context_management_tokens 131072 \
  --context_window_tokens 262144 \
  --question_workers 2 \
  "${EXTRA_ARGS[@]}"


# 10. Run BrowseComp with fugue_agent using 10 Qwen agents (8001:8005 = 5:5).
bash "$RUN_CONFIGURABLE" \
  --multi_agent_setting fugue_agent \
  --dataset bc \
  --version fugue_manual_bc_10agent_qwen_5x8001_5x8005_v1 \
  --eval_data_path "$SAM_ROOT/data/BrowseComp/eval_bc_100.jsonl" \
  --results_dir "$SAM_ROOT/data/BrowseComp/results" \
  --logs_base_dir "$SAM_ROOT/data/BrowseComp/logs" \
  --visit_max_content_tokens 95000 \
  --search_api_key "$RAG_API_KEY" \
  --jina_api_key "$RAG_API_KEY" \
  --agent_families "$FUGUE_10_FAMILIES" \
  --agent_models "$FUGUE_10_MODELS" \
  --agent_urls "$FUGUE_10_URLS" \
  --agent_api_keys "$FUGUE_10_KEYS" \
  --question_workers 1 \
  "${EXTRA_ARGS[@]}"
