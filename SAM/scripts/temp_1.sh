cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# # Browsecomp
# # bash run_task.sh qwen bc --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --version bc_single_context128k_naive_eval200_final --llm_timeout 600
# bash run_task_with_discardtool.sh qwen bc --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --context_management_tokens 65536 --version bc_single_context128k_budget64k_discard_eval200_final --llm_timeout 600
# bash run_task_with_recentk.sh qwen bc --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --context_management_tokens 65536 --keep_recent_turns 10 --version bc_single_context128k_budget64k_recent10_eval200_final --llm_timeout 600
# bash run_task_with_sum.sh qwen bc --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --context_management_tokens 65536 --version bc_single_context128k_budget64k_sum_eval200_final --llm_timeout 600

# # Browsecomp-ZH前两个
# bash run_task.sh qwen bc_zh --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --version bc_zh_single_context128k_naive_eval200_final --llm_timeout 600
# bash run_task_with_discardtool.sh qwen bc_zh --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --context_management_tokens 65536 --version bc_zh_single_context128k_budget64k_discard_eval200_final --llm_timeout 600

# # HLE前两个
# bash run_task.sh qwen hle --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --version hle_single_context128k_naive_eval100_final --llm_timeout 600
# bash run_task_with_discardtool.sh qwen hle --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --context_management_tokens 65536 --version hle_single_context128k_budget64k_discard_eval100_final --llm_timeout 600


# Memory v2
bash run_task_with_mem_v2.sh qwen bc --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model Qwen3-30B-A3B-Instruct-2507 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --context_management_tokens 65536 --memory_model Qwen3.5-9B-RL --memory_model_base_url http://172.24.77.60:8003/v1 --memory_model_api_key EMPTY --memory_prompt_max_pages 10 --version bc_single_context128k_budget64k_mem_v2_eval200_final --llm_timeout 600
bash run_task_with_mem_v2.sh qwen bc_zh --reasoning_model_base_url http://localhost:8001/v1 --auxiliary_model Qwen3-30B-A3B-Instruct-2507 --auxiliary_model_base_url http://172.24.77.60:8002/v1 --reasoning_output_max_tokens 51200 --context_window_tokens 131072 --context_management_tokens 65536 --memory_model Qwen3.5-9B-RL --memory_model_base_url http://172.24.77.60:8003/v1 --memory_model_api_key EMPTY --memory_prompt_max_pages 10 --version bc_zh_single_context128k_budget64k_mem_v2_eval200_final --llm_timeout 600
