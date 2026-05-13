#!/usr/bin/env bash
set -euo pipefail

# vLLM embedding server launcher.
# Defaults align with build/search scripts in this repo.

MODEL_NAME="${MODEL_NAME:-bge-m3}"
PORT="${PORT:-25891}"
GPU_IDS="${GPU_IDS:-4,5,6,7}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.15}"
TP_SIZE="${TP_SIZE:-4}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

echo "Starting vLLM embedding model '${MODEL_NAME}' on port ${PORT}"
echo "GPUs: ${GPU_IDS} | tensor_parallel=${TP_SIZE} | gpu_mem_util=${GPU_MEM_UTIL}"

vllm serve "${MODEL_NAME}" \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --disable-log-requests
