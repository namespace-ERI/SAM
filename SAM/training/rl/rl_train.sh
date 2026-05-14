#!/bin/bash
set -euo pipefail
set -x

export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SAM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# -----------------------------
# User-editable RL config
# Edit these values directly.
# -----------------------------
SLIME_ROOT=${SLIME_ROOT:-}
MEGATRON_ROOT=${MEGATRON_ROOT:-}

MODEL_NAME=Qwen3.5-9B
MODEL_ROOT=${MODEL_ROOT:-}
HF_CHECKPOINT=${HF_CHECKPOINT:-${MODEL_ROOT:+${MODEL_ROOT}/${MODEL_NAME}}}
REF_LOAD=${REF_LOAD:-${SCRIPT_DIR}/checkpoints/${MODEL_NAME}_torch_dist}

RL_DATA_ROOT=${RL_DATA_ROOT:-${SAM_ROOT}/data_process/rl/outputs/reasoner_memory_rl_run1}
PROMPT_DATA=${RL_DATA_ROOT}/reasoner_memory_rl_train.jsonl
EVAL_PROMPT_DATA=${RL_DATA_ROOT}/reasoner_memory_rl_eval_small50.jsonl
EVAL_DATASET_NAME=eval
INPUT_KEY=prompt
LABEL_KEY=label
METADATA_KEY=metadata
APPLY_CHAT_TEMPLATE=1
LOSS_MASK_TYPE=qwen3_5

OUTPUT_ROOT=${SCRIPT_DIR}/outputs/${MODEL_NAME}
LOAD_DIR=${OUTPUT_ROOT}/slime
SAVE_DIR=${OUTPUT_ROOT}/slime
SAVE_INTERVAL=20

CUDA_VISIBLE_DEVICES=2,3,4,5,6,7
MASTER_ADDR=127.0.0.1
SOCKET_IFNAME=eth0
HOSTFILE=
SSH_USER=yuyang
ACTOR_NUM_NODES=1
ACTOR_NUM_GPUS_PER_NODE=6
NUM_GPUS_PER_NODE=6

ROLLOUT_BATCH_SIZE=3
N_SAMPLES_PER_PROMPT=1
GLOBAL_BATCH_SIZE=12
MICRO_BATCH_SIZE=1
USE_DYNAMIC_GLOBAL_BATCH_SIZE=1
USE_DYNAMIC_BATCH_SIZE=0
NUM_ROLLOUT=500
SEQ_LENGTH=40960
ROLLOUT_MAX_CONTEXT_LEN=65536
ROLLOUT_MAX_PROMPT_LEN=
ROLLOUT_MAX_RESPONSE_LEN=2048
ROLLOUT_TEMPERATURE=1.0

EVAL_INTERVAL=200
N_SAMPLES_PER_EVAL_PROMPT=1
SKIP_EVAL_BEFORE_TRAIN=1
EVAL_TEMPERATURE=0.0
EVAL_MAX_CONTEXT_LEN=${ROLLOUT_MAX_CONTEXT_LEN}
EVAL_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN}

TENSOR_MODEL_PARALLEL_SIZE=2
PIPELINE_MODEL_PARALLEL_SIZE=1
CONTEXT_PARALLEL_SIZE=1
MAX_TOKENS_PER_GPU=16384
LOG_PROBS_MAX_TOKENS_PER_GPU=8192
LOG_PROBS_CHUNK_SIZE=2048

ROLLOUT_NUM_GPUS_PER_ENGINE=2
SGLANG_MEM_FRACTION_STATIC=0.70

LR=1e-6
WEIGHT_DECAY=0.1

RM_TYPE=deepscaler
CUSTOM_RM_PATH=
CUSTOM_ROLLOUT_PATH=custom_rollout.generate_rollout
CUSTOM_GENERATE_PATH=
CUSTOM_REWARD_POST_PROCESS_PATH=custom_rollout.reward_post_process

CONSULT_RL_REASONER_MODEL=Qwen3.5-35B-A3B
CONSULT_RL_REASONER_BASE_URL=http://localhost:8001/v1
CONSULT_RL_REASONER_API_KEY=EMPTY
CONSULT_RL_REASONER_TEMPERATURE=0.0
CONSULT_RL_REASONER_MAX_TOKENS=2048
CONSULT_RL_REASONER_MAX_STEPS=8
CONSULT_RL_MAX_PAGES_PER_MEMORY_CALL=1
CONSULT_RL_PAGE_CHUNK_TOKENS=32768
CONSULT_RL_MAX_TOOL_CALLS_PER_TURN=1
CONSULT_RL_TRAIN_BRANCH_FACTOR=3
CONSULT_RL_EVAL_BRANCH_FACTOR=1
CONSULT_RL_BRANCHING_DEPTH=2
CONSULT_RL_DEEP_TERMINAL_MAX_EFFECTIVE_STEPS=4
CONSULT_RL_ENV_WORKERS=3

USE_WANDB=1
WANDB_MODE=online
WANDB_API_KEY=${WANDB_API_KEY:-}
WANDB_PROJECT=slime-dev
WANDB_GROUP=qwen3.5-9b-memory-consult-tree
WANDB_TEAM=
WANDB_HOST=
WANDB_DIR=${OUTPUT_ROOT}/wandb

CLEANUP_OLD_PROCESSES=1

export HF_CHECKPOINT REF_LOAD PROMPT_DATA EVAL_PROMPT_DATA
export CONSULT_RL_REASONER_BASE_URL CONSULT_RL_REASONER_API_KEY CONSULT_RL_REASONER_MODEL
export CONSULT_RL_REASONER_TEMPERATURE CONSULT_RL_REASONER_MAX_TOKENS CONSULT_RL_REASONER_MAX_STEPS
export CONSULT_RL_MAX_PAGES_PER_MEMORY_CALL CONSULT_RL_PAGE_CHUNK_TOKENS CONSULT_RL_MAX_TOOL_CALLS_PER_TURN
export CONSULT_RL_TRAIN_BRANCH_FACTOR CONSULT_RL_EVAL_BRANCH_FACTOR CONSULT_RL_BRANCHING_DEPTH
export CONSULT_RL_DEEP_TERMINAL_MAX_EFFECTIVE_STEPS CONSULT_RL_ENV_WORKERS
export CUDA_VISIBLE_DEVICES

if [ "${CLEANUP_OLD_PROCESSES}" = "1" ]; then
  pkill -f sglang || true
  ray stop --force || true
  sleep 2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
else
  NVLINK_COUNT=0
fi
if [ "${NVLINK_COUNT}" -gt 0 ]; then
  HAS_NVLINK=1
else
  HAS_NVLINK=0
fi
echo "HAS_NVLINK: ${HAS_NVLINK} (detected ${NVLINK_COUNT} NVLink references)"

if [ ! -d "${SLIME_ROOT}" ]; then
  echo "SLIME_ROOT is required and must point to the slime checkout."
  exit 1
fi

if [ ! -d "${MEGATRON_ROOT}" ]; then
  echo "MEGATRON_ROOT is required and must point to the Megatron-LM checkout."
  exit 1
fi

if [ ! -d "${HF_CHECKPOINT}" ]; then
  echo "HF_CHECKPOINT is required and must point to the model checkpoint."
  exit 1
fi

if [ ! -d "${REF_LOAD}" ]; then
  echo "Megatron checkpoint not found: ${REF_LOAD}"
  echo "Convert the HF checkpoint first with:"
  echo "  cd ${SLIME_ROOT}"
  echo "  source ${SCRIPT_DIR}/models/qwen3.5-9B.sh"
  echo "  PYTHONPATH=${SLIME_ROOT}:${MEGATRON_ROOT} python3 tools/convert_hf_to_torch_dist.py \\"
  echo "    \"\${MODEL_ARGS[@]}\" \\"
  echo "    --hf-checkpoint ${HF_CHECKPOINT} \\"
  echo "    --save ${REF_LOAD}"
  exit 1
fi

if [ -z "${PROMPT_DATA}" ]; then
  echo "PROMPT_DATA is not set."
  echo "Example:"
  echo "  PROMPT_DATA=/path/to/train.jsonl bash ${SCRIPT_DIR}/rl_train.sh"
  exit 1
fi

if [ ! -f "${PROMPT_DATA}" ]; then
  echo "PROMPT_DATA does not exist: ${PROMPT_DATA}"
  exit 1
fi

if [ -z "${CONSULT_RL_REASONER_MODEL}" ]; then
  echo "CONSULT_RL_REASONER_MODEL is required."
  exit 1
fi
if [ -z "${CONSULT_RL_REASONER_BASE_URL}" ]; then
  echo "CONSULT_RL_REASONER_BASE_URL is required."
  exit 1
fi
if [ -z "${CONSULT_RL_REASONER_API_KEY}" ]; then
  echo "CONSULT_RL_REASONER_API_KEY is required."
  exit 1
fi

if [ -n "${EVAL_PROMPT_DATA}" ] && [ ! -f "${EVAL_PROMPT_DATA}" ]; then
  echo "EVAL_PROMPT_DATA does not exist: ${EVAL_PROMPT_DATA}"
  exit 1
fi

if [ "${USE_DYNAMIC_GLOBAL_BATCH_SIZE}" != "1" ]; then
  EXPECTED_GBS=$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))
  if [ "${GLOBAL_BATCH_SIZE}" -ne "${EXPECTED_GBS}" ]; then
    echo "GLOBAL_BATCH_SIZE (${GLOBAL_BATCH_SIZE}) should equal ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT (${EXPECTED_GBS}) when dynamic global batch size is disabled."
    exit 1
  fi
fi

TOTAL_TRAIN_GPUS=$((ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE))
MODEL_PARALLEL_PRODUCT=$((TENSOR_MODEL_PARALLEL_SIZE * PIPELINE_MODEL_PARALLEL_SIZE * CONTEXT_PARALLEL_SIZE))
if [ "${MODEL_PARALLEL_PRODUCT}" -le 0 ]; then
  echo "Invalid model parallel configuration: ${MODEL_PARALLEL_PRODUCT}"
  exit 1
fi
if [ $((TOTAL_TRAIN_GPUS % MODEL_PARALLEL_PRODUCT)) -ne 0 ]; then
  echo "Total training GPUs (${TOTAL_TRAIN_GPUS}) must be divisible by tensor/pipeline/context parallel product (${MODEL_PARALLEL_PRODUCT})."
  exit 1
fi
DATA_PARALLEL_SIZE=$((TOTAL_TRAIN_GPUS / MODEL_PARALLEL_PRODUCT))
MICRO_BATCH_TIMES_DP=$((MICRO_BATCH_SIZE * DATA_PARALLEL_SIZE))
if [ $((GLOBAL_BATCH_SIZE % MICRO_BATCH_TIMES_DP)) -ne 0 ]; then
  echo "GLOBAL_BATCH_SIZE (${GLOBAL_BATCH_SIZE}) must be divisible by MICRO_BATCH_SIZE (${MICRO_BATCH_SIZE}) * DATA_PARALLEL_SIZE (${DATA_PARALLEL_SIZE})."
  exit 1
fi
echo "Batch config: total_train_gpus=${TOTAL_TRAIN_GPUS}, dp=${DATA_PARALLEL_SIZE}, micro_batch=${MICRO_BATCH_SIZE}, global_batch=${GLOBAL_BATCH_SIZE}"

mkdir -p "${LOAD_DIR}" "${SAVE_DIR}"

source "${SCRIPT_DIR}/models/qwen3.5-9B.sh"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_LOAD}"
   --load "${LOAD_DIR}"
   --save "${SAVE_DIR}"
   --save-interval "${SAVE_INTERVAL}"
)

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key "${INPUT_KEY}"
   --label-key "${LABEL_KEY}"
   --metadata-key "${METADATA_KEY}"
   --rollout-shuffle
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
   --rollout-temperature "${ROLLOUT_TEMPERATURE}"
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --balance-data
)
if [ "${USE_DYNAMIC_GLOBAL_BATCH_SIZE}" = "1" ]; then
  ROLLOUT_ARGS+=(--use-dynamic-global-batch-size)
fi
if [ -n "${ROLLOUT_MAX_PROMPT_LEN}" ]; then
  ROLLOUT_ARGS+=(--rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN}")
fi
if [ "${APPLY_CHAT_TEMPLATE}" = "1" ]; then
  ROLLOUT_ARGS+=(--apply-chat-template)
fi
if [ -n "${CUSTOM_RM_PATH}" ]; then
  ROLLOUT_ARGS+=(--custom-rm-path "${CUSTOM_RM_PATH}")
else
  ROLLOUT_ARGS+=(--rm-type "${RM_TYPE}")
fi
if [ -n "${CUSTOM_ROLLOUT_PATH}" ]; then
  ROLLOUT_ARGS+=(--rollout-function-path "${CUSTOM_ROLLOUT_PATH}")
fi
if [ -n "${CUSTOM_GENERATE_PATH}" ]; then
  ROLLOUT_ARGS+=(--custom-generate-function-path "${CUSTOM_GENERATE_PATH}")
fi
if [ -n "${CUSTOM_REWARD_POST_PROCESS_PATH}" ]; then
  ROLLOUT_ARGS+=(--custom-reward-post-process-path "${CUSTOM_REWARD_POST_PROCESS_PATH}")
fi

EVAL_ARGS=()
if [ -n "${EVAL_PROMPT_DATA}" ]; then
  EVAL_ARGS=(
     --eval-interval "${EVAL_INTERVAL}"
     --eval-prompt-data "${EVAL_DATASET_NAME}" "${EVAL_PROMPT_DATA}"
     --n-samples-per-eval-prompt "${N_SAMPLES_PER_EVAL_PROMPT}"
     --eval-temperature "${EVAL_TEMPERATURE}"
     --eval-max-context-len "${EVAL_MAX_CONTEXT_LEN}"
     --eval-max-response-len "${EVAL_MAX_RESPONSE_LEN}"
     --eval-top-p 1
  )
  if [ "${SKIP_EVAL_BEFORE_TRAIN}" = "1" ]; then
    EVAL_ARGS+=(--skip-eval-before-train)
  fi
fi

PERF_ARGS=(
   --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}"
   --sequence-parallel
   --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE}"
   --context-parallel-size "${CONTEXT_PARALLEL_SIZE}"
   --seq-length "${SEQ_LENGTH}"
   --micro-batch-size "${MICRO_BATCH_SIZE}"
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --calculate-per-token-loss
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
   --log-probs-max-tokens-per-gpu "${LOG_PROBS_MAX_TOKENS_PER_GPU}"
   --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE}"
)
if [ "${USE_DYNAMIC_BATCH_SIZE}" = "1" ]; then
  PERF_ARGS+=(--use-dynamic-batch-size)
fi

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --disable-rewards-normalization
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR}"
   --lr-decay-style constant
   --weight-decay "${WEIGHT_DECAY}"
   --adam-beta1 0.9
   --adam-beta2 0.98
)

WANDB_ARGS=()
if [ "${USE_WANDB}" = "1" ]; then
  WANDB_ARGS=(
     --use-wandb
     --wandb-project "${WANDB_PROJECT}"
     --wandb-group "${WANDB_GROUP}"
  )
  if [ -n "${WANDB_MODE}" ]; then
    WANDB_ARGS+=(--wandb-mode "${WANDB_MODE}")
  fi
  if [ -n "${WANDB_DIR}" ]; then
    WANDB_ARGS+=(--wandb-dir "${WANDB_DIR}")
  fi
  if [ -n "${WANDB_API_KEY}" ]; then
    WANDB_ARGS+=(--wandb-key "${WANDB_API_KEY}")
  fi
  if [ -n "${WANDB_TEAM}" ]; then
    WANDB_ARGS+=(--wandb-team "${WANDB_TEAM}")
  fi
  if [ -n "${WANDB_HOST}" ]; then
    WANDB_ARGS+=(--wandb-host "${WANDB_HOST}")
  fi
fi

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
   --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --loss-mask-type "${LOSS_MASK_TYPE}"
)

export no_proxy="127.0.0.1,localhost,${MASTER_ADDR}"

cd "${SCRIPT_DIR}"

ray start --head \
  --node-ip-address "${MASTER_ADDR}" \
  --num-gpus "${ACTOR_NUM_GPUS_PER_NODE}" \
  --disable-usage-stats \
  --dashboard-host=0.0.0.0 \
  --dashboard-port=8265

if [ -n "${HOSTFILE}" ]; then
  for WORKER_IP in $(awk '{print $1}' "${HOSTFILE}"); do
    if [[ "${WORKER_IP}" == "${MASTER_ADDR}" ]]; then
      continue
    fi
    echo "Starting Ray worker on ${WORKER_IP}"
    ssh "${SSH_USER}@${WORKER_IP}" \
      "pkill -f sglang || true; ray stop --force || true; ray start --address=${MASTER_ADDR}:6379 --num-gpus ${ACTOR_NUM_GPUS_PER_NODE} --node-ip-address ${WORKER_IP} --disable-usage-stats" &
  done
  wait
fi

RUNTIME_ENV_JSON=$(cat <<EOF_JSON
{
  "env_vars": {
    "no_proxy": "${no_proxy}",
    "GLOO_SOCKET_IFNAME": "${SOCKET_IFNAME}",
    "TP_SOCKET_IFNAME": "${SOCKET_IFNAME}",
    "MASTER_ADDR": "${MASTER_ADDR}",
    "PYTHONPATH": "${SCRIPT_DIR}:${SLIME_ROOT}:${MEGATRON_ROOT}",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_ALLOC_CONF": "${PYTORCH_ALLOC_CONF}",
    "NCCL_NVLS_ENABLE": "${HAS_NVLINK}",
    "CONSULT_RL_REASONER_BASE_URL": "${CONSULT_RL_REASONER_BASE_URL}",
    "CONSULT_RL_REASONER_API_KEY": "${CONSULT_RL_REASONER_API_KEY}",
    "CONSULT_RL_REASONER_MODEL": "${CONSULT_RL_REASONER_MODEL}",
    "CONSULT_RL_REASONER_TEMPERATURE": "${CONSULT_RL_REASONER_TEMPERATURE}",
    "CONSULT_RL_REASONER_MAX_TOKENS": "${CONSULT_RL_REASONER_MAX_TOKENS}",
    "CONSULT_RL_REASONER_MAX_STEPS": "${CONSULT_RL_REASONER_MAX_STEPS}",
    "CONSULT_RL_MAX_PAGES_PER_MEMORY_CALL": "${CONSULT_RL_MAX_PAGES_PER_MEMORY_CALL}",
    "CONSULT_RL_PAGE_CHUNK_TOKENS": "${CONSULT_RL_PAGE_CHUNK_TOKENS}",
    "CONSULT_RL_MAX_TOOL_CALLS_PER_TURN": "${CONSULT_RL_MAX_TOOL_CALLS_PER_TURN}",
    "CONSULT_RL_TRAIN_BRANCH_FACTOR": "${CONSULT_RL_TRAIN_BRANCH_FACTOR}",
    "CONSULT_RL_EVAL_BRANCH_FACTOR": "${CONSULT_RL_EVAL_BRANCH_FACTOR}",
    "CONSULT_RL_BRANCHING_DEPTH": "${CONSULT_RL_BRANCHING_DEPTH}",
    "CONSULT_RL_ENV_WORKERS": "${CONSULT_RL_ENV_WORKERS}"
  }
}
EOF_JSON
)

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${SCRIPT_DIR}/train.py" \
   --actor-num-nodes "${ACTOR_NUM_NODES}" \
   --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}" \
   --num-gpus-per-node "${NUM_GPUS_PER_NODE}" \
   --colocate \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}"
