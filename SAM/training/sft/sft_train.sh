#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SAM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

nproc_per_node="${NPROC_PER_NODE:-8}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
swift_bin="${SWIFT_BIN:-swift}"
python_bin="${PYTHON_BIN:-python3}"

model_path="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
dataset_path="${DATASET_PATH:-$SAM_ROOT/data_process/sft/all_data/memory_page_summary_full_messages_only_merged_rl_dedup_shuffled.jsonl}"
eval_samples="${EVAL_SAMPLES:-200}"
output_dir="${OUTPUT_DIR:-$SCRIPT_DIR/outputs/qwen3_5_9b_full}"

total_samples=$(wc -l < "$dataset_path")
if (( total_samples <= eval_samples )); then
    echo "Dataset only has $total_samples samples, cannot reserve $eval_samples for eval." >&2
    exit 1
fi

split_dataset_ratio=$("$python_bin" - <<PY
total_samples = int("$total_samples")
eval_samples = int("$eval_samples")
print((eval_samples + 0.5) / total_samples)
PY
)

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
NPROC_PER_NODE=$nproc_per_node \
CUDA_VISIBLE_DEVICES=$gpu_ids \
"$swift_bin" sft \
    --model "$model_path" \
    --train_type "full" \
    --dataset "$dataset_path" \
    --split_dataset_ratio "$split_dataset_ratio" \
    --data_seed 42 \
    --torch_dtype bfloat16 \
    --num_train_epochs  2 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --eval_strategy steps \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 100000 \
    --output_dir "$output_dir" \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 16 \
    --model_author Qwen \
    --model_name Qwen3.5-9B-Full-SFT \
    --deepspeed zero3 \
    --attn_impl flash_attn \
    --use_logits_to_keep true \
    --use_liger_kernel true
