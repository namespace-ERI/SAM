#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/build_memory_page_sft.py"

# ---------------------------
# 直接修改下面这段配置即可。
# 常用流程：
# 1. 先设 STAGE="all"
# 2. 填 INPUT_PATH / OUTPUT_DIR
# 3. 填 CONTEXT_WINDOW
# 4. 填 MODEL / BASE_URL / API_KEY
# 5. 小样本测试时把 MAX_TRAJECTORIES 设小一点
# ---------------------------

# 运行阶段：
# preprocess: 只做轨迹标准化，不调用模型
# generate  : 只基于已标准化的数据生成 summary 标注
# all       : 先 preprocess，再 generate
STAGE="all"

# 输入数据路径：
# 可以是单个 jsonl / arrow、目录，或通配路径
# 如果目录里同时有 .arrow 和 .jsonl，脚本会优先读取 .arrow 分片
# 这样指向 OpenSeeker_dataset 目录时会默认走全量数据，而不是 first5 样例
INPUT_PATH="${INPUT_PATH:-$SAM_ROOT/data/OpenSeeker_dataset}"

# 输出目录：
# 本次运行产生的所有文件都会写到这里
# 包括 normalized_trajectories.jsonl、memory_page_summary_sft.jsonl 等
# OUTPUT_DIR="${SCRIPT_DIR}/outputs/memory_page_sft_$(date -u +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/outputs/memory_page_sft_$(date -u +%Y%m%d_%H%M%S)}"

# 模拟 page-memory flush 时使用的 context window 大小，单位是 token
# 这个值越小，越容易触发 flush，生成的 page-summary 样本通常越多
CONTEXT_WINDOW=65536

# 从第几条原始轨迹开始处理，通常保持 0
START_INDEX=0

# 最多处理多少条“有效轨迹”：
# 这里的“有效”指的是：在当前 CONTEXT_WINDOW 下，至少能触发 1 次 flush，
# 从而至少生成 1 条 page-summary 标注样本。
# 所以即使设成 10，也不会被那些长度根本不超窗的短轨迹占掉名额。
# 留空 "" 表示不限制。
MAX_TRAJECTORIES=5000

# 用来生成 page summary 的强模型配置
# 仅在 STAGE=generate/all 且 MOCK_SUMMARY=false 时生效
MODEL="gpt-5.4"
BASE_URL="https://aigc.x-see.cn/v1"
API_KEY="${API_KEY:-}"

# 单次 summary 生成允许输出的最大 token 数
MAX_RESPONSE_TOKENS=4096

# 生成温度：
# 越低越稳定，越高越发散
# 做标注数据通常建议用较低温度，比如 0.3
TEMPERATURE=1.0

# 单次请求超时时间，单位秒
REQUEST_TIMEOUT_S=120

# 请求失败后的最大重试次数
MAX_RETRIES=6

# 每次重试之间等待的秒数
RETRY_SLEEP_S=3

# generate 阶段的并发数：
# 会并发处理多条轨迹，并且每条轨迹完成后立即把 merged JSONL 追加落盘
# 如果接口有频率限制，可以适当调小
NUM_WORKERS=4

# 每处理多少条轨迹打印一次日志
LOG_EVERY=50

# 是否断点续跑：
# true  = 如果 per_trajectory 或 merged 进度里已有结果就跳过/续跑
# false = 从头开始跑当前 OUTPUT_DIR 下的内容
RESUME=true

# 是否启用 mock summary：
# true  = 不调用真实 API，只跑通整条数据处理流程
# false = 调用上面配置的模型接口生成真实标注
# 本地检查脚本逻辑时可设为 true
MOCK_SUMMARY=false

# 额外追加给 Python 脚本的参数
# 一般不需要改；如果要补充特殊参数，可以这样写：
# EXTRA_ARGS=(--preprocessed-path /path/to/normalized_trajectories.jsonl)
EXTRA_ARGS=()

# ---------------------------
# 配置区结束
# ---------------------------

cmd=(
  python3 "${PY_SCRIPT}"
  --stage "${STAGE}"
  --input "${INPUT_PATH}"
  --output-dir "${OUTPUT_DIR}"
  --context-window "${CONTEXT_WINDOW}"
  --start-index "${START_INDEX}"
  --max-response-tokens "${MAX_RESPONSE_TOKENS}"
  --temperature "${TEMPERATURE}"
  --request-timeout-s "${REQUEST_TIMEOUT_S}"
  --max-retries "${MAX_RETRIES}"
  --retry-sleep-s "${RETRY_SLEEP_S}"
  --num-workers "${NUM_WORKERS}"
  --log-every "${LOG_EVERY}"
)

if [[ -n "${MAX_TRAJECTORIES}" ]]; then
  cmd+=(--max-trajectories "${MAX_TRAJECTORIES}")
fi

if [[ "${RESUME}" == "true" ]]; then
  cmd+=(--resume)
fi

if [[ "${MOCK_SUMMARY}" == "true" ]]; then
  cmd+=(--mock-summary)
fi

if [[ "${STAGE}" != "preprocess" && "${MOCK_SUMMARY}" != "true" ]]; then
  if [[ -z "${MODEL}" || -z "${BASE_URL}" ]]; then
    echo "MODEL and BASE_URL must be set when STAGE is generate/all and MOCK_SUMMARY=false." >&2
    exit 1
  fi

  cmd+=(
    --model "${MODEL}"
    --base-url "${BASE_URL}"
    --api-key "${API_KEY}"
  )
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  cmd+=("${EXTRA_ARGS[@]}")
fi

if [[ $# -gt 0 ]]; then
  cmd+=("$@")
fi

printf 'Running command:\n'
printf ' %q' "${cmd[@]}"
printf '\n'

exec "${cmd[@]}"
